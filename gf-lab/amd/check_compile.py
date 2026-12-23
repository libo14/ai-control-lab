"""Offline compiler-only smoke check; no AMD device required. Not a benchmark."""
import os,sys,torch,triton
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'inference/src'))
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from goodfire_inference import rolling_mean as r,covariance as c
def check(k,types,constants,warps):
    sig=types.split()+['constexpr']*len(constants)
    assert len(sig)==len(k.arg_names),(k.arg_names,sig)
    src=ASTSource(fn=k,signature=dict(zip(k.arg_names,sig)),constexprs=constants)
    arch=os.getenv('GF_ARCH','gfx942')
    a=triton.compile(src,target=GPUTarget("hip",arch,64),options={'num_warps':warps})
    print(arch,k.__name__,len(a.asm["hsaco"]),flush=True)
check(r._rolling_mean_max_incremental_kernel,'*fp32 *i32 *i8 *fp32 *i32 *fp32',dict(C=4,W=16,B=512,STAGES=4),1)
check(r._rolling_mean_tail_update_kernel,'*fp32 *i32 *i8 *fp32 *i32 *fp32 *i32',dict(C=4,W=16),1)
check(r._meanmax_decode_kernel,'*fp32 *i64 *i64 *fp32 *fp32 *fp32 i32 i32 i32 i32 i32',dict(W=16,BLOCK=4),4)
check(r._running_max_varlen_kernel,'*fp32 *i32 *i8 *fp32 *fp32 *fp32 i32',dict(BLOCK_CHANNELS=32,BLOCK_TIME=128),4)
check(c._fold_kernel,'*fp32 *i64 *i64 *i64 *i64 *i64 *i64 *i1 i32 *fp32 *fp32 *i8 *fp32 *fp32 *fp32 *i64 *i64 *i64 *i64 *fp32 i32 i32 i32 i32 i32 i32',dict(BLOCK=32,D=16,K=2,S=16,OPEN_LENGTH=1,CLOSE_LENGTH=1,EPS=1.e-4,HAS_CHECKPOINTS=True),4)

