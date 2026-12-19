import os,sys
d=sys.argv[1]; names=['rmsnorm','matvec','add','silu_mul','rope','kv_write','attention','embed']
out=['#pragma once','#include <cstdint>','#include <cstddef>']
for n in names:
    b=open(os.path.join(d,'spv',n+'.spv'),'rb').read()
    out.append(f'static const uint32_t {n}_spv[] = {{'+','.join('0x%08x'%x for x in __import__('struct').unpack('<%dI'%(len(b)//4),b))+f'}};')
    out.append(f'static const size_t {n}_spv_size = {len(b)};')
open(os.path.join(d,'shaders_generated.h'),'w',encoding='utf-8').write('\n'.join(out)+'\n')
print('header bytes',os.path.getsize(os.path.join(d,'shaders_generated.h')))
