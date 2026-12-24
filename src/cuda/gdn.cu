// Tiny Y07 trace ABI (gdn_ref.py): one block, one warp per value head.
// Each lane owns one value column throughout the recurrent update.
namespace {
struct Frame {
    float x[8], qkv[512], features[512], tail[1536], alpha[8], b[8], z[256];
    float rate[8], decay[8], beta[8], pair[8];
    float q[256], k[256], v[256], read[256], delta[256], memory[8192];
    float y[256], norm[256], gate[256], gated[256], output[8];
};
struct Params {
    float qkv[4096], a[64], b[64], z[2048], conv[2048];
    float log_a[8], bias[8], gamma[32], output[2048];
};
struct Carry {float tail[1536], memory[8192];};
static_assert(sizeof(Frame)==13376*4 && sizeof(Params)==10416*4 && sizeof(Carry)==9728*4,"GDN ABI");
__device__ float dot(const float *a,const float *b,int n) {
    float acc=0.f;
    for(int i=0;i<n;i++) acc+=a[i]*b[i];
    return acc;
}
__device__ float sigmoid(float x) {return 1.f/(1.f+expf(-x));}
}
extern "C" __global__ void lf_gdn(const Params *p, Carry *s, Frame *trace, unsigned start, unsigned count LF_LIVE) {
    const int j=threadIdx.x, h=j/32, lane=j%32, pair=h/2;
    __shared__ float x[8], f[512], q[256], k[256], y[256], gated[256];
    __shared__ float qi[8], ki[8], inv[8], decay[8], beta[8];
    for(unsigned t=0;t<count;++t){
        Frame &r=trace[t];
#ifdef LF_GRAPH
        if(j<8) x[j]=r.x[j]=live[j];
#else
        if(j<8) x[j]=r.x[j]=(int((37*((start+t)*8+j)+11)%127)-63)/64.f;
#endif
        __syncthreads();
        for(int i=j;i<512;i+=256){
            float raw=r.qkv[i]=dot(p->qkv+8*i,x,8);
            const float *w=p->conv+4*i;
            float v=w[0]*s->tail[i]+w[1]*s->tail[512+i]+w[2]*s->tail[1024+i]+w[3]*raw;
            f[i]=r.features[i]=v*sigmoid(v);
            r.tail[i]=s->tail[i]=s->tail[512+i];
            r.tail[512+i]=s->tail[512+i]=s->tail[1024+i];
            r.tail[1024+i]=s->tail[1024+i]=raw;
        }
        float z=r.z[j]=dot(p->z+8*j,x,8);
        __syncthreads();
        if(lane==0){
            float a=r.alpha[h]=dot(p->a+8*h,x,8);
            float b=r.b[h]=dot(p->b+8*h,x,8);
            float u=a+p->bias[h], rate=r.rate[h]=-expf(p->log_a[h]);
            decay[h]=r.decay[h]=expf(rate*(u>20.f?u:log1pf(expf(u))));
            beta[h]=r.beta[h]=sigmoid(b);
            r.pair[h]=pair;
            const float *a0=f+pair*32, *b0=a0+128;
            qi[h]=1.f/sqrtf(dot(a0,a0,32)+1.e-6f);
            ki[h]=1.f/sqrtf(dot(b0,b0,32)+1.e-6f);
        }
        __syncthreads();
        q[j]=r.q[j]=f[pair*32+lane]*qi[h]/sqrtf(32.f);
        k[j]=r.k[j]=f[128+pair*32+lane]*ki[h];
        float v=r.v[j]=f[256+j];
        __syncthreads();
        float read=0.f;
        for(int i=0;i<32;++i){
            int index=1024*h+32*i+lane;
            s->memory[index]*=decay[h];
            read+=s->memory[index]*k[32*h+i];
        }
        r.read[j]=read;
        float d=r.delta[j]=(v-read)*beta[h], value=0.f;
        for(int i=0;i<32;++i){
            int index=1024*h+32*i+lane;
            s->memory[index]+=k[32*h+i]*d;
            r.memory[index]=s->memory[index];
            value+=s->memory[index]*q[32*h+i];
        }
        y[j]=r.y[j]=value;
        __syncthreads();
        if(lane==0) inv[h]=1.f/sqrtf(dot(y+h*32,y+h*32,32)/32.f+1.e-6f);
        __syncthreads();
        r.norm[j]=value*inv[h]*p->gamma[lane];
        r.gate[j]=sigmoid(z);
        gated[j]=r.gated[j]=r.norm[j]*r.gate[j];
        __syncthreads();
        if(j<8) r.output[j]=dot(p->output+256*j,gated,256);
        __syncthreads();
    }
}
