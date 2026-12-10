"""Build the pinned native ASMC with an explicit additional WOMD input reader."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import subprocess
import os
import sys

PIN = 'ede1247b908e25884af85c8d18a8506763890f52'
ROAD_SOURCE_SHA = '012ec6134f4831c0a5585450a94c8bcc4add004dacc91de162a6408075cbc2a4'


def _map_overlay(base, output):
    """Add explicit WOMD map metadata; retain legacy MGeo behavior by default."""
    include=output/'include/Behavior/Map';include.mkdir(parents=True,exist_ok=True)
    def replace_once(text,old,new):
        if text.count(old)!=1:raise ValueError('native map insertion point changed: '+old[:60])
        return text.replace(old,new)
    link=(base/'src/Behavior/Map/link_info.hpp').read_text()
    link=replace_once(link,'struct LinkInfo {',
        'struct WomdNeighborSegment { double start_s=0,end_s=0; std::string target; bool crossable=false; };\nstruct LinkInfo {')
    link=replace_once(link,'int ego_lane=-1;',
        'int ego_lane=-1; bool womd_segment_adjacency=false; std::vector<WomdNeighborSegment> womd_left_neighbors,womd_right_neighbors;')
    (include/'link_info.hpp').write_text(link)
    stop=(base/'src/Behavior/Map/stop_line_info.hpp').read_text()
    stop=replace_once(stop,'bool valid=false;',
        'bool valid=false; std::string womd_controlled_link_id; double womd_controlled_link_s=0;')
    (include/'stop_line_info.hpp').write_text(stop)
    sources={}
    mgeo=(base/'src/Behavior/Map/mgeo_loader.cpp').read_text()
    anchor='      link.ego_lane = intValue(value, "ego_lane", -1);'
    mgeo=replace_once(mgeo,anchor,anchor+'\n#include "womd_lane_load.inc"')
    anchor='      stop_line.traffic_light_id = textValue(value, "traffic_light_id");'
    mgeo=replace_once(mgeo,anchor,anchor+'''
      if(node_root["schema_version"].as<std::string>("")=="autonav.womd_lanes/v1") {
        stop_line.womd_controlled_link_id=value["womd_controlled_link_id"].as<std::string>();
        stop_line.womd_controlled_link_s=value["womd_controlled_link_s"].as<double>();
        if(!links_.count(stop_line.womd_controlled_link_id)||!std::isfinite(stop_line.womd_controlled_link_s))
          throw std::runtime_error("invalid WOMD controlled lane");
      }''')
    anchor='  if (current_it == links_.end()) return false;'
    mgeo=replace_once(mgeo,anchor,anchor+'\n#include "womd_next_stop.inc"')
    sources['src/Behavior/Map/mgeo_loader.cpp']=mgeo
    route=(base/'src/Behavior/Map/route_manager.cpp').read_text()
    anchor='    if (!route_end_nodes.count(stop.node_id)) continue;'
    route=replace_once(route,anchor,'''    if(stop.womd_controlled_link_id.empty()) {
      if (!route_end_nodes.count(stop.node_id)) continue;
    } else if(std::find(ids.begin(),ids.end(),stop.womd_controlled_link_id)==ids.end()) continue;''')
    sources['src/Behavior/Map/route_manager.cpp']=route
    feature=(base/'src/Behavior/Feature/feature_builder.cpp').read_text()
    anchor='    feature.route.current_link_valid = true;'
    feature='#include "lane_segment_input.hpp"\n'+replace_once(feature,anchor,
        '    autonav_asmc::select_lane_segment(current_link,feature.ego.map_s);\n'+anchor)
    sources['src/Behavior/Feature/feature_builder.cpp']=feature
    hard=(base/'src/Behavior/Rule/hard_rule_filter.cpp').read_text()
    anchor='  if (feature.risk.pedestrian_risk) {'
    sources['src/Behavior/Rule/hard_rule_filter.cpp']=replace_once(hard,anchor,
        '#include "womd_stop_hard.inc"\n'+anchor)
    decision=(base/'src/Behavior/Decision/behavior_decision.cpp').read_text()
    anchor='  if (context.enable.avoid) {'
    sources['src/Behavior/Decision/behavior_decision.cpp']=replace_once(decision,anchor,
        '#include "womd_stop_target.inc"\n'+anchor)
    paths={}
    for relative,content in sources.items():
        path=output/Path(relative).name;path.write_text(content);paths[relative]=path
    return paths


def build_core(workspace, output, python_prefix):
    workspace, output, python_prefix = map(lambda p:Path(p).resolve(),(workspace,output,python_prefix))
    upstream=workspace/'upstream';base=upstream/'src/asmc_planner'
    pin=subprocess.check_output(['git','rev-parse','HEAD'],cwd=upstream,text=True).strip()
    if pin!=PIN:
        raise ValueError('ASMC upstream pin mismatch')
    subprocess.run(['git','diff','--exit-code','HEAD','--','src/asmc_planner'],cwd=upstream,
                   check=True,stdout=subprocess.DEVNULL)
    native=Path(__file__).resolve().parent/'native'
    source=base/'src/Frenet/Map/AvoidRoadMap.cpp'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=ROAD_SOURCE_SHA:
        raise ValueError('original road source changed')
    output.mkdir(parents=True,exist_ok=True);(output/'objects').mkdir(exist_ok=True)
    map_sources=_map_overlay(base,output)
    anchor='    const auto product = YAML::LoadFile(areas), markings = YAML::LoadFile(lines);'
    original=source.read_text()
    if original.count(anchor)!=1:
        raise ValueError('road loader insertion point changed')
    patched='#include "road_snapshot.hpp"\n'+original.replace(anchor,anchor+'\n#include "womd_road_load.inc"')
    generated=output/'AvoidRoadMap.cpp';generated.write_text(patched)
    cmake=re.sub(r'#.*','',(base/'CMakeLists.txt').read_text())
    sources=[]
    for name in ['asmc_signal_policy_core','asmc_planner_frenet_core','asmc_planner_lane_reference_core','asmc_planner_behavior_core']:
        sources.extend(re.search(r'add_library\('+name+r'\s+(.*?)\)',cmake,re.S).group(1).split())
    sources.extend(['src/Behavior/Decision/behavior_decision.cpp','src/Behavior/Decision/behavior_scorer.cpp',
        'src/Behavior/Decision/transition_condition.cpp','src/Behavior/Feature/DynamicObjectPolicy.cpp',
        'src/Behavior/Feature/feature_builder.cpp','src/Behavior/Feature/object_projector.cpp',
        'src/Behavior/Map/mgeo_loader.cpp','src/Behavior/Map/route_manager.cpp',
        'src/Behavior/Rule/hard_rule_filter.cpp','src/Output/Behavior/data_logger.cpp',
        'src/Output/Behavior/utils.cpp','src/Parser/Traffic/mock_traffic_light_provider.cpp'])
    # Build-only logging shim and generated message headers are pinned by the
    # existing isolated toolchain manifest; never install ROS into the host.
    sysroot=workspace/'toolchain/sysroot';lib=sysroot/'usr/lib/x86_64-linux-gnu'
    ros_core=workspace/'toolchain/ros-source/roscpp_core'
    flags=['g++','-std=c++17','-O2','-fPIC','-pthread']+['-I'+str(p) for p in
        [output/'include',workspace/'native-execution/include',base/'src',source.parent,upstream/'src/asmc_geometry/include',upstream/'src/asmc_msgs/include',
         workspace/'native-build/shims',sysroot/'usr/include',python_prefix/'include',native]+
        [ros_core/d/'include' for d in ['rostime','cpp_common','roscpp_traits','roscpp_serialization']]]+[
        f'-DFRENET_PACKAGE_SRC_DIR="{base}/src"']
    def compile_one(relative):
        path=generated if relative=='src/Frenet/Map/AvoidRoadMap.cpp' else map_sources.get(relative,base/relative)
        obj=output/'objects'/relative.replace('/','_').replace('.cpp','.o')
        command=flags+['-I'+str((base/relative).parent),'-c',str(path),'-o',str(obj)]
        run=subprocess.run(command,capture_output=True,text=True)
        return dict(source=relative,compiled_source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    command=command,object=str(obj),returncode=run.returncode,error=run.stderr)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(compile_one,sources))
    report=dict(upstream=PIN,scope='NATIVE_ASMC_WITH_WOMD_DATA_READER',sources=rows,
        adapter_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in native.glob('*') if p.is_file()})
    if all(r['returncode']==0 for r in rows):
        command=['g++','-shared','-pthread','-Wl,--no-undefined']+[r['object'] for r in rows]+[
            '-L'+str(lib),'-Wl,-rpath,'+str(lib),'-lyaml-cpp','-l:libcrypto.so.3','-o',str(output/'libasmc_womd_core.so')]
        run=subprocess.run(command,capture_output=True,text=True)
        report.update(link_returncode=run.returncode,link_error=run.stderr,link_command=command)
    (output/'build-report.json').write_text(json.dumps(report,indent=2)+'\n')
    if any(r['returncode'] for r in rows) or report.get('link_returncode')!=0:
        raise RuntimeError('native build failed; see '+str(output/'build-report.json'))
    return report


def build_planning_runtime(workspace, output, *, regenerate_messages=True, include_behavior=True):
    """Compile original PlanningPort/RunV2 with synchronous evaluation transport.

    This creates a library, not a simulator or an evaluation result. The caller
    must deliver observations, intents and clock updates explicitly.
    """
    workspace, output = Path(workspace).resolve(), Path(output).resolve()
    base = workspace/'upstream/src/asmc_planner'
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=workspace/'upstream',text=True).strip()!=PIN:
        raise ValueError('ASMC upstream pin mismatch')
    native=Path(__file__).resolve().parent/'native'
    ros=workspace/'toolchain/ros-source';sysroot=workspace/'toolchain/sysroot'
    output.mkdir(parents=True,exist_ok=True)
    include=output/'include';(include/'Planning').mkdir(parents=True,exist_ok=True)
    original=(base/'src/Planning/PlanningPort.hpp').read_text()
    anchor='    friend class asmc_planner::Planner;'
    if original.count(anchor)!=1:
        raise ValueError('PlanningPort access insertion point changed')
    (include/'Planning/PlanningPort.hpp').write_text(original.replace(anchor,
        anchor+'\n#include "planning_evaluation_port.inc"'))
    if include_behavior:
        (include/'Parser').mkdir(exist_ok=True)
        original_behavior=(base/'src/Parser/BehaviorInput.hpp').read_text()
        anchor_behavior=' private:\n  void runOnce();'
        if original_behavior.count(anchor_behavior)!=1:
            raise ValueError('BehaviorInput access insertion point changed')
        (include/'Parser/BehaviorInput.hpp').write_text('#include "womd_behavior.hpp"\n'+original_behavior.replace(anchor_behavior,
            '#include "behavior_evaluation_port.inc"\n'+anchor_behavior))
        behavior_source=(base/'src/Parser/BehaviorInput.cpp').read_text()
        anchor='  UrbanFeature decision_feature=feature;'
        if behavior_source.count(anchor)!=1:raise ValueError('WOMD behavior input insertion point changed')
        (output/'BehaviorInput.cpp').write_text(behavior_source.replace(anchor,
            '  womd_road_stop_.apply(feature);\n'+anchor))
    msgdirs={k:ros/'common_msgs'/k/'msg' for k in ['geometry_msgs','visualization_msgs','nav_msgs','sensor_msgs']}
    msgdirs.update(std_msgs=ros/'std_msgs/msg')
    msgdirs.update({k:workspace/'upstream/src'/k/'msg' for k in ['asmc_msgs','planning_inputs']})
    msgdirs['morai_msgs']=workspace/'upstream/src/MORAI-ROS_morai_msgs/msg'
    env=dict(os.environ);env['PYTHONDONTWRITEBYTECODE']='1'
    env['PYTHONPATH']=os.pathsep.join(map(str,[ros/'genmsg/src',ros/'gencpp/src',sysroot/'usr/lib/python3/dist-packages']))
    rows=[]
    def run(command, **metadata):
        result=subprocess.run(list(map(str,command)),capture_output=True,text=True,env=env)
        return dict(command=list(map(str,command)),returncode=result.returncode,error=result.stderr,**metadata)
    if regenerate_messages:
        requested={'asmc_msgs': ['BehaviorCommand','BehaviorContext','FrenetFeedback','PlanFeedback','Trajectory','VehicleState'],
                   'planning_inputs':['DetectedObjectArray'],'std_msgs':['Bool','UInt8MultiArray'],
                   'visualization_msgs':['MarkerArray']}
        if include_behavior:
            requested['asmc_msgs']+=['TrafficLightDetection','UrbanFeatureDebug','SensorFrameTiming']
            requested['morai_msgs']=['ObjectStatusList']
            requested['sensor_msgs']=['CompressedImage']
            requested['std_msgs']+=['String']
        required=set()
        def require(package,name):
            if (package,name) in required:
                return
            required.add((package,name))
            for line in (msgdirs[package]/(name+'.msg')).read_text().splitlines():
                fields=line.partition('#')[0].split()
                if len(fields)<2 or '=' in fields[1]:
                    continue
                typ=fields[0].split('[')[0]
                if typ=='Header':
                    require('std_msgs','Header')
                elif '/' in typ:
                    require(*typ.split('/'))
                elif typ[0].isupper():
                    require(package,typ)
        for package,names in requested.items():
            for name in names:
                require(package,name)
        for package,name in sorted(required):
            directory=msgdirs[package]
            dest=include/package;dest.mkdir(exist_ok=True)
            message=directory/(name+'.msg')
            row=run([sys.executable,ros/'gencpp/scripts/gen_cpp.py',message,'-p',package,'-o',dest,
                '-e',ros/'gencpp/scripts']+sum([['-I',k+':'+str(v)] for k,v in msgdirs.items()],[]))
            rows.append(row)
            if row['returncode']:
                (output/'message-build.json').write_text(json.dumps(rows,indent=2)+'\n')
                raise RuntimeError(row['error'])
        (output/'message-build.json').write_text(json.dumps(rows,indent=2)+'\n')
    core=ros/'roscpp_core'
    xmlrpc=ros/'ros_comm/utilities/xmlrpcpp'
    xmlrpc_pin=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ros/'ros_comm',text=True).strip()
    if xmlrpc_pin!='30483a9f218f1545eec16d3934bf3cb042e2cb5b':
        raise ValueError('official XML-RPC dependency pin mismatch')
    includes=[include,workspace/'womd-native/include',native/'transport',native,Path(sys.executable).resolve().parent.parent/'include',base/'src',workspace/'upstream/src/asmc_geometry/include',
        workspace/'upstream/src/asmc_msgs/include',sysroot/'usr/include',xmlrpc/'include',xmlrpc/'include/xmlrpcpp',xmlrpc/'libb64/include']+[
        core/d/'include' for d in ['rostime','cpp_common','roscpp_traits','roscpp_serialization']]
    flags=['g++','-std=c++17','-O2','-fPIC','-pthread']+['-I'+str(p) for p in includes]
    # Replay source time and receipt time both use the simulation clock. Retain
    # the official ROS duration/serialization implementations; no wall-time
    # timeout is caused merely by running the simulator slower than real time.
    clock_source=core/'rostime/src/time.cpp'
    clock_original=clock_source.read_text()
    anchor_clock='    SteadyTime t;\n    ros_steadytime(t.sec, t.nsec);\n\n    return t;'
    if clock_original.count(anchor_clock)!=1:
        raise ValueError('official steady clock adapter point changed')
    generated_clock=output/'simulation_time.cpp'
    generated_clock.write_text(clock_original.replace(anchor_clock,
        '    const Time t = Time::now();\n    return SteadyTime(t.sec, t.nsec);'))
    c_objects=[]
    for name in ['cencode','cdecode']:
        obj=output/(name+'.o')
        row=run(['gcc','-O2','-fPIC','-I'+str(xmlrpc/'libb64/include'),'-c',
                 xmlrpc/'libb64/src'/(name+'.c'),'-o',obj])
        if row['returncode']:raise RuntimeError(row['error'])
        c_objects.append(obj)
    clock=run(flags+['-shared','-Wl,--no-undefined',generated_clock,
        core/'rostime/src/duration.cpp',core/'rostime/src/rate.cpp',
        core/'roscpp_serialization/src/serialization.cpp',xmlrpc/'src/XmlRpcValue.cpp',
        xmlrpc/'src/XmlRpcUtil.cpp']+c_objects+['-o',output/'libasmc_clock.so'])
    if clock['returncode']:
        raise RuntimeError(clock['error'])
    sources=['Output/PlanningFeedback.cpp','Output/PlanningOutput.cpp','Parser/BehaviorCommandAdapter.cpp',
        'Parser/PlanningInput.cpp','Parser/StaticMissionPolicy.cpp','Parser/PlanningInputCallbacks.cpp',
        'Parser/RuntimeConfig.cpp','Planning/LegacyCycleCompatibility.cpp','Planning/PlanningPort.cpp',
        'Planning/HighwayReferencePort.cpp','Planning/TargetProjection.cpp','Visualization/PlanningMarkers.cpp',
        'Execution/Acceptance/CommandExecutionManager.cpp','Execution/Acceptance/CommandFingerprint.cpp',
        'Execution/RequestTransaction.cpp','Execution/IntentEncoder.cpp']
    if include_behavior:
        sources+=['Parser/BehaviorInput.cpp','Parser/DetectedObjects.cpp','Parser/MoraiObjects.cpp',
                  'Parser/Traffic/ros_traffic_light_provider.cpp','Signal/SignalShadow.cpp',
                  'Output/BehaviorMessages.cpp','Visualization/Behavior/behavior_visualization.cpp']
    (output/'objects').mkdir(exist_ok=True)
    def compile_one(relative):
        source=base/'src'/relative;obj=output/'objects'/relative.replace('/','_').replace('.cpp','.o')
        if relative=='Parser/BehaviorInput.cpp':source=output/'BehaviorInput.cpp'
        return run(flags+['-I'+str((base/'src'/relative).parent),'-c',source,'-o',obj],source=relative,object=str(obj),
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(compile_one,sources))
    report=dict(upstream=PIN,scope='NATIVE_PLANNING_RUNTIME_SYNCHRONOUS_TRANSPORT_NOT_DRIVING',sources=rows,
        clock_build=clock,xmlrpc_pin=xmlrpc_pin,
        morai_messages_pin=subprocess.check_output(['git','rev-parse','HEAD'],cwd=workspace/'upstream/src/MORAI-ROS_morai_msgs',text=True).strip(),
        clock_original_sha256=hashlib.sha256(clock_source.read_bytes()).hexdigest(),
        clock_adapter_sha256=hashlib.sha256(generated_clock.read_bytes()).hexdigest(),
        adapter_sha256={str(p.relative_to(native)):hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in native.rglob('*') if p.is_file()})
    if all(r['returncode']==0 for r in rows):
        paths=[workspace/'womd-native',output,sysroot/'usr/lib/x86_64-linux-gnu']
        libs=sum([['-L'+str(p),'-Wl,-rpath,'+str(p)] for p in paths],[])
        report['link']=run(['g++','-shared','-pthread','-Wl,--no-undefined']+[r['object'] for r in rows]+libs+[
            '-lasmc_womd_core','-lasmc_clock','-lyaml-cpp','-l:libcrypto.so.3','-o',output/'libasmc_planning.so'])
    (output/'build-report.json').write_text(json.dumps(report,indent=2)+'\n')
    failures=[r for r in rows if r['returncode']]
    if failures or report.get('link',{}).get('returncode')!=0:
        raise RuntimeError('native runtime build failed; see '+str(output/'build-report.json'))
    if include_behavior:
        build_bridge(output)
    return report


def build_bridge(output):
    """Build the typed input/output bridge against a completed runtime build."""
    output=Path(output).resolve()
    report=json.loads((output/'build-report.json').read_text())
    if report.get('link',{}).get('returncode')!=0:
        raise ValueError('completed native runtime build required')
    command=report['sources'][0]['command']
    flags=command[:command.index('-c')]
    link=report['link']['command'];start=next(i for i,arg in enumerate(link) if arg.startswith('-L'))
    source=Path(__file__).resolve().parent/'native/planning_bridge.cpp'
    command=flags+['-shared','-Wl,--no-undefined',str(source),'-L'+str(output),'-lasmc_planning']+link[start:-2]+[
        '-o',str(output/'libplanning_bridge.so')]
    result=subprocess.run(command,capture_output=True,text=True)
    record=dict(command=command,returncode=result.returncode,error=result.stderr,
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (output/'bridge-build.json').write_text(json.dumps(record,indent=2)+'\n')
    if result.returncode:raise RuntimeError(result.stderr)
    return record
