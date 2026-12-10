#!/usr/bin/env python3
"""Print the current recorded collection composition (read-only)."""
import argparse
import json
from pathlib import Path
from autonav.evaluation.sac.collection_composition import snapshot


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=snapshot(args.run)
    output=args.output or args.run/'visualization/five-behavior/composition.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(output)
    print(f'수집 구성 저장: {output}\n전이 {result["local_transitions"]} · 실제 tick {result["ticks"]} · 완료 episode {result["completed_episodes"]}\n새 학습/정책 실행 없음 · 주행 성능 평가 아님')


if __name__=='__main__':
    main()
