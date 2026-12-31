// 3x3 convolutions of the restoration network, WASM SIMD.
#include <wasm_simd128.h>
#define N 344            /* largest tile side, margins included */
static float A[N*N*32] __attribute__((aligned(16))), B[N*N*32] __attribute__((aligned(16)));
static float W[70000] __attribute__((aligned(16)));
float *input(void){return A;}
float *weights(void){return W;}
static void layer(const float*src,float*dst,int H,int Wd,int ci,int vo,const float*w,const float*b,int act){
  const v128_t k=wasm_f32x4_splat(0.1f);
  for(int y=0;y<H;y++)for(int x=0;x<Wd;x++){
    v128_t s[8]; for(int o=0;o<vo;o++)s[o]=wasm_v128_load(b+4*o);
    v128_t s0=s[0],s1=s[1],s2=s[2],s3=s[3],s4=s[4],s5=s[5],s6=s[6],s7=s[7];
    const float*q=w;
    for(int dy=-1;dy<2;dy++){int yy=y+dy;yy=yy<0?0:yy>=H?H-1:yy;
      for(int dx=-1;dx<2;dx++){int xx=x+dx;xx=xx<0?0:xx>=Wd?Wd-1:xx;
        const float*p=src+(yy*Wd+xx)*ci;
        if(vo==8)for(int c=0;c<ci;c++,q+=32){v128_t v=wasm_v128_load32_splat(p+c);
#define M(i) s##i=wasm_f32x4_add(s##i,wasm_f32x4_mul(v,wasm_v128_load(q+4*i)));
          M(0)M(1)M(2)M(3)M(4)M(5)M(6)M(7)}
        else for(int c=0;c<ci;c++,q+=4){v128_t v=wasm_v128_load32_splat(p+c);M(0)}
      }}
    float*d=dst+(y*Wd+x)*vo*4;
#define S(i) wasm_v128_store(d+4*i,act?wasm_f32x4_pmax(wasm_f32x4_mul(s##i,k),s##i):s##i);
    S(0) if(vo==8){S(1)S(2)S(3)S(4)S(5)S(6)S(7)}
  }
}
/* weights: per layer w[3][3][in][out] then bias[out]; last layer padded to 4 outputs.
   input: H*W*5 floats at input(); returns H*W*4 floats (residual rgb + pad) */
float *run(int H,int Wd){
  const float*w=W; float*s=A,*d=B; int ci=5;
  for(int l=0;l<8;l++){int vo=l==7?1:8;
    layer(s,d,H,Wd,ci,vo,w,w+9*ci*vo*4,l<7);
    w+=9*ci*vo*4+vo*4; ci=32; float*t=s;s=d;d=t;}
  return s;
}
