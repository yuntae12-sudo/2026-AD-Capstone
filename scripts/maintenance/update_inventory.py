"""Generate a reviewable inventory; does not change curated artifact hashes."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

from autonav.paths import repository_root

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True,help='reviewable JSON destination')
args=parser.parse_args()
root=repository_root()
# Config paths and relative hashes use the repository, regardless of caller CWD.
import os
os.chdir(root)
head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
tracked=set(subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],text=True).split('\0')[:-1])
tracked={p for p in tracked if (root/p).is_file()}
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
records=json.loads((root/'experiments/catalog.json').read_text())['records']
config_paths=sorted(p for p in tracked if p.startswith('configs/') and Path(p).suffix in ('.json','.yaml','.yml'))
import yaml
configs=[]
for path in config_paths:
 d=yaml.safe_load(Path(path).read_text());d=d if isinstance(d,dict) else {}
 linked=[r['id'] for r in records if r.get('runtime',{}).get('configuration')==path
         or any(a['path']==path and a['storage']=='repository' for a in r['artifacts'])]
 refs=[]
 def walk(v):
  if isinstance(v,dict):
   for item in v.values():walk(item)
  elif isinstance(v,list):
   for item in v:walk(item)
  elif isinstance(v,str) and v.startswith('configs/') and Path(v).suffix in ('.json','.yaml','.yml'):refs.append(v)
 walk(d)
 role=Path(path).parts[1]
 category=('CURRENT_HANDOFF_CONFIGURATION' if any(r['classification']=='CURRENT_HANDOFF' for r in records if r['id'] in linked) else 'INDEXED' if linked else role.upper()+'_CONFIGURATION')
 configs.append(dict(path=path,sha256=h(path),classification=category,records=linked,configuration_references=sorted(set(refs)),declared_status=d.get('status',d.get('pilot_status')),declared_training_permitted=d.get('training_permitted')))
from scripts.__main__ import COMMANDS
canonical={v[0]:k for k,v in COMMANDS.items()}; entries=[]
for path in sorted(p for p in tracked|{'scripts/__main__.py','scripts/project_catalog.py'} if p.startswith('scripts/') and p.endswith('.py')):
 text=Path(path).read_text();t=ast.parse(text)
 executable=any(isinstance(n,ast.If) and '__name__' in ast.unparse(n.test) and '__main__' in ast.unparse(n.test) for n in t.body)
 category='COMMON_ENTRYPOINT' if path in canonical else 'COMPATIBILITY_ENTRYPOINT' if 'Compatibility' in text[:300] or 'compatibility' in text[:300] else 'DIAGNOSTIC_ENTRYPOINT' if path.startswith('scripts/diagnostics/') and executable else 'RESEARCH_ENTRYPOINT' if executable else 'SHARED_HELPER'
 entries.append(dict(path=path,classification=category,executable_guard=executable,command=canonical.get(path)))
args.output.write_text(json.dumps(dict(schema_version=1,basis_commit=head,scope='ALL_TRACKED_CONFIGURATIONS_AND_SCRIPT_MODULES; no-use proof is not inferred from a missing index reference',configurations=configs,scripts=entries),ensure_ascii=False,indent=2)+'\n')
