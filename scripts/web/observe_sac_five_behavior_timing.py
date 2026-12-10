#!/usr/bin/env python3
"""Observe existing log flush boundaries for 5-behavior SAC, without attaching.

Linux inotify timestamps are observation times, not instrumented function/GPU
kernel times. Ambiguous/coalesced pairs are excluded. No policy is invoked.
"""
from autonav.paths import repository_root
import argparse
from collections import Counter
import ctypes
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import select
import statistics
import struct
import subprocess
import sys
import threading
import time
from zoneinfo import ZoneInfo

ROOT=repository_root()

from scripts.web.sac_five_behavior_dashboard import process_matches, last_line


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def summary(values):
    if not values:
        return dict(n=0,mean_ms=None,median_ms=None,p95_ms=None,total_seconds=0)
    xs=sorted(values)
    return dict(n=len(xs),mean_ms=1000*statistics.mean(xs),median_ms=1000*statistics.median(xs),
                p95_ms=1000*xs[max(0,math.ceil(.95*len(xs))-1)],total_seconds=sum(xs))


class Intervals:
    def __init__(self):
        self.pending=None
        self.previous=None
        self.ticks={}
        self.samples={k:[] for k in ('collection','learner','post_tick_bookkeeping')}
        self.excluded=Counter()
        self.seen=Counter()
        self.update_ids=[]
        self.finite_updates=0
        self.records=[]

    def event(self,kind,row,at,ambiguous=False,group=None):
        self.seen[kind]+=1
        if ambiguous:
            self.excluded['coalesced_'+kind]+=1
            self.pending=self.previous=None
            self.ticks.clear()
            return
        if kind=='ticks':
            self.ticks[(row['episode_uid'],row['tick'])]=(at,group)
            if len(self.ticks)>512:
                del self.ticks[next(iter(self.ticks))]
        elif kind=='decisions':
            key=(row['episode_uid'],row['tick'])
            if self.previous:
                p=self.previous
                if key==(p['uid'],p['tick']+p['delta']):
                    if group is not None and p['group']==group:
                        self.excluded['same_notification_batch_collection']+=1
                    else:self.add('collection',at-p['at'],row)
                else:
                    self.excluded['episode_or_tick_boundary']+=1
            if self.pending:
                self.excluded['decision_without_observed_update']+=1
            tick_seen=self.ticks.get((key[0],key[1]+row['delta_ticks']-1))
            if tick_seen is not None:
                if group is not None and tick_seen[1]==group:
                    self.excluded['same_notification_batch_post_tick']+=1
                else:self.add('post_tick_bookkeeping',at-tick_seen[0],row)
            self.previous=None
            self.pending=dict(at=at,uid=key[0],tick=key[1],delta=row['delta_ticks'],group=group) if row['transition_inserted'] else None
        elif kind=='updates':
            self.update_ids.append(row['update'])
            finite=all(not isinstance(v,(float,int)) or math.isfinite(v) for v in row.values())
            self.finite_updates+=int(row.get('state_finite') is True and finite)
            if self.pending:
                if group is not None and self.pending['group']==group:
                    self.excluded['same_notification_batch_learner']+=1
                else:self.add('learner',at-self.pending['at'],dict(episode_uid=self.pending['uid'],tick=self.pending['tick']))
                self.previous=dict(self.pending,at=at,group=group)
                self.pending=None
            else:
                self.previous=None
                self.excluded['update_without_observed_decision']+=1

    def add(self,kind,seconds,row):
        if seconds<=0:
            self.excluded['nonpositive_'+kind]+=1
            return
        self.samples[kind].append(seconds)
        self.records.append(dict(stage=kind,seconds=seconds,episode_uid=row['episode_uid'],tick=row['tick']))


class Tail:
    def __init__(self,path):
        self.path=path
        stat=path.stat();self.identity=(stat.st_dev,stat.st_ino)
        self.offset=stat.st_size
        with path.open('rb') as stream:
            stream.seek(max(0,self.offset-1));last=stream.read()
        self.discard_prefix=bool(last and last!=b'\n')
        self.buffer=b''

    def read(self):
        stat=self.path.stat()
        if (stat.st_dev,stat.st_ino)!=self.identity or stat.st_size<self.offset:
            raise ValueError('observed log replaced or truncated')
        with self.path.open('rb') as stream:
            stream.seek(self.offset);chunk=stream.read(stat.st_size-self.offset)
        self.offset+=len(chunk)
        parts=(self.buffer+chunk).split(b'\n');self.buffer=parts.pop()
        if self.discard_prefix and parts:
            parts.pop(0);self.discard_prefix=False
        return [json.loads(x) for x in parts if x]


def cpu_seconds(pid):
    parts=(Path('/proc')/str(pid)/'stat').read_text().rsplit(') ',1)[1].split()
    return (int(parts[11])+int(parts[12]))/os.sysconf('SC_CLK_TCK')


def observe(run,duration):
    report=json.loads((run/'report.json').read_text())
    if report.get('versions',{}).get('runner')!='five_behavior_joint_v1' or not process_matches(report,run):
        raise ValueError('requires the exact currently running five-behavior process')
    pid=report['pid'];begin=now();start=time.monotonic();cpu_start=cpu_seconds(pid)
    counters=Intervals();resources=[];stop=threading.Event()
    initial_update=last_line(run/'updates.jsonl').get('update',0)
    def gpu_samples():
        while not stop.is_set():
            try:
                r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total',
                    '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=2)
                resources.append(dict(at_seconds=time.monotonic()-start,value=r.stdout.strip(),returncode=r.returncode))
            except (OSError,subprocess.TimeoutExpired) as exc:
                resources.append(dict(at_seconds=time.monotonic()-start,error=str(exc)))
                return
            stop.wait(1)
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(os.O_NONBLOCK|os.O_CLOEXEC)
    if fd<0:
        raise OSError(ctypes.get_errno(),'inotify_init1')
    watches={};tails={}
    thread=threading.Thread(target=gpu_samples,daemon=True)
    try:
        for kind in ('ticks','decisions','updates'):
            path=run/(kind+'.jsonl')
            if path.is_symlink() or path.resolve().parent!=run:
                raise ValueError('unsafe log path')
            wd=libc.inotify_add_watch(fd,os.fsencode(path),0x2) # IN_MODIFY only
            if wd<0:raise OSError(ctypes.get_errno(),'inotify_add_watch')
            watches[wd]=kind;tails[kind]=Tail(path)
        thread.start()
        group=0
        while time.monotonic()-start<duration:
            if not select.select([fd],[],[],min(.2,max(0,duration-(time.monotonic()-start))))[0]:
                continue
            data=os.read(fd,65536);offset=0;group+=1
            while offset<len(data):
                wd,mask,cookie,length=struct.unpack_from('iIII',data,offset);offset+=16+length
                if mask&0x4000:raise RuntimeError('inotify queue overflow; timing cannot be trusted')
                if wd not in watches:continue
                kind=watches[wd];rows=tails[kind].read();at=time.monotonic()
                for row in rows:counters.event(kind,row,at,ambiguous=len(rows)>1,group=group)
        elapsed=time.monotonic()-start
        try:
            cpu_used=cpu_seconds(pid)-cpu_start
        except FileNotFoundError:
            cpu_used=None  # The user process may finish during observation.
    finally:
        stop.set()
        if thread.is_alive():thread.join(3)
        os.close(fd)
    current=json.loads((run/'report.json').read_text());latest=last_line(run/'updates.jsonl')
    stages={k:summary(v) for k,v in counters.samples.items()}
    observed_total=stages['collection']['total_seconds']+stages['learner']['total_seconds']
    return dict(schema='five_behavior_external_timing_v1',run=run.name,scope='OBSERVED_LOG_BOUNDARIES_NOT_FUNCTION_PROFILE',
        started_at=begin,finished_at=now(),pid=pid,duration_seconds=elapsed,
        initial_update=initial_update,final_update=latest.get('update',initial_update),
        observed_updates=len(counters.update_ids),finite_updates=counters.finite_updates,
        update_ids=counters.update_ids,process_cpu_percent=100*cpu_used/elapsed if cpu_used is not None else None,logical_cpus=os.cpu_count(),
        stages=stages,paired_collection_fraction=stages['collection']['total_seconds']/observed_total if observed_total else None,
        observed_events=dict(counters.seen),excluded=dict(counters.excluded),resource_samples=resources,
        intervals=counters.records,run_status=current['status'],
        provenance=dict(observer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        execution_versions=report['versions']),
        limitations=['외부에서 완성된 로그 줄을 읽은 시각 차이입니다. 함수 자체/GPU kernel 시간은 아닙니다.',
            '수집 구간은 직전 update 로그부터 같은 episode의 다음 decision 로그까지이며 루프/기록 비용을 포함합니다.',
            '학습 구간은 decision 로그부터 update 로그까지이며 배치 추출·전송·검증·SAC 계산·기록을 포함합니다.',
            'post-tick 후처리는 수집 구간에 포함된 부분이므로 다른 두 구간과 합산하지 않습니다.',
            'episode 경계·시작/종료의 잘린 구간·관찰 시 여러 줄이 합쳐진 구간은 제외합니다.',
            '정책 추론/후보 생성·검사/환경 step 개별 시간은 이 측정으로 분리할 수 없습니다.',
            'GPU 수치는 디스플레이/다른 프로그램을 포함하며 학습 프로세스 전용 수치가 아닙니다.'])


def publish_dashboard(run,result):
    """Publish a small, explicitly dated snapshot; never change training logs."""
    if result['run']!=run.name:
        raise ValueError('timing run mismatch')
    target=run/'visualization'/'five-behavior'/'timing.json'
    if not target.resolve().is_relative_to(run.resolve()):
        raise ValueError('dashboard output escapes run directory')
    target.parent.mkdir(parents=True,exist_ok=True)
    snapshot={k:v for k,v in result.items() if k not in ('intervals','resource_samples','update_ids')}
    temporary=target.with_name('timing.'+str(os.getpid())+'.tmp')
    try:
        with temporary.open('x') as stream:
            json.dump(snapshot,stream,ensure_ascii=False,indent=2,allow_nan=False)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=45)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--publish-dashboard',action='store_true',help='Publish the dated observation snapshot to this run dashboard')
    args=parser.parse_args()
    if not 5<=args.seconds<=60:parser.error('--seconds must be between 5 and 60')
    if args.output.exists():parser.error('--output already exists; choose a new file to preserve prior measurements')
    result=observe(args.run.resolve(),args.seconds)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    if args.publish_dashboard:publish_dashboard(args.run.resolve(),result)
    print(json.dumps({k:result[k] for k in ('started_at','finished_at','initial_update','final_update','finite_updates','observed_updates','process_cpu_percent','stages','excluded')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
