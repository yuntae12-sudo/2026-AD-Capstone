"""Native reader compatibility and fail-closed corrupted input checks."""
import ctypes as C
from pathlib import Path
import shutil

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[3]/'outputs/asmc_pd_baseline_review'
pytestmark=pytest.mark.skipif(not (ROOT/'womd-native/libroad_probe.so').exists(),
                             reason='isolated native road builds unavailable')


def library(name):
    lib=C.CDLL(str(ROOT/name/'libroad_probe.so'))
    lib.road_create.argtypes=[C.c_char_p];lib.road_create.restype=C.c_void_p
    lib.road_error.restype=C.c_char_p
    lib.road_footprint.argtypes=[C.c_void_p]+[C.c_double]*5
    lib.road_destroy.argtypes=[C.c_void_p]
    return lib


def test_original_kcity_reader_matches_before_and_after():
    folder=ROOT/'upstream/src/asmc_planner/config/hd_map'
    old,new=library('native-build'),library('womd-native')
    handles=[lib.road_create(str(folder).encode()) for lib in [old,new]]
    assert all(handles)
    try:
        points=np.loadtxt(ROOT/'upstream/R_KR_PG_KATRI/2026_molit_comp_global_path.txt')[:,:2]
        examined=accepted=0
        for i in range(0,len(points)-1,11):
            x,y=points[i];delta=points[i+1]-points[i];yaw=np.arctan2(delta[1],delta[0])
            for offset in [-6.,-2.,0.,2.,6.]:
                pose=[x-np.sin(yaw)*offset,y+np.cos(yaw)*offset,yaw,5.286,2.332]
                a,b=[lib.road_footprint(handle,*pose) for lib,handle in zip([old,new],handles)]
                assert a==b
                examined+=1;accepted+=a
        assert examined>2000 and 0<accepted<examined
    finally:
        for lib,handle in zip([old,new],handles):lib.road_destroy(handle)


@pytest.mark.parametrize('filename',['drivable.json','lines.json','drivable_grid.rle'])
def test_native_loader_rejects_changed_snapshot_bytes(tmp_path,filename):
    candidates=sorted((ROOT/'womd-maps').glob('*/drivable.json'))
    if not candidates:pytest.skip('WOMD export unavailable')
    folder=candidates[0].parent
    for name in ['drivable.json','lines.json','drivable_grid.rle']:
        shutil.copyfile(folder/name,tmp_path/name)
    lib=library('womd-native');h=lib.road_create(str(tmp_path).encode())
    assert h,lib.road_error().decode()
    lib.road_destroy(h)
    with (tmp_path/filename).open('ab') as stream:stream.write(b'\n')
    assert not lib.road_create(str(tmp_path).encode())
    assert 'mismatch' in lib.road_error().decode()
