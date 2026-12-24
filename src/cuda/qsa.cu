// Isolated Tiny QSA. A cache slot is written once. All lengths are causal prefixes.
namespace indexed {
struct Weights {
    float k[128*8], v[128*8], kn[64], index[640*8], iq[128], ik[128];
    float qg[2048*8], qn[64], out[8*1024];
};
struct Cache {
    float k[4224][128], v[4224][128], raw[4224][128], group[1056][128];
};
struct Trace {
    float iq[512], scores[1056], rows[2051], q[1024], gate[1024];
    float prob[16*2051], attended[1024], gated[1024], output[8];
};
static_assert(sizeof(Weights)==128512 && sizeof(Cache)==4224*416*4 && sizeof(Trace)==40539*4,"QSA layout");
#ifdef LF_GRAPH
__device__ float project_live(const float *w,const float *live){
    float a=0.f;for(int i=0;i<8;++i)a+=w[i]*live[i];return a;
}
#define LF_PROJECT(w,pos) project_live(w,live)
#else
#define LF_PROJECT(w,pos) project8(w,pos)
__device__ float project8(const float *w,int pos){
    float a=0.f;
    for(int i=0;i<8;++i) a+=w[i]*((int((37*(pos*8+i)+11)%127)-63)/64.f);
    return a;
}
#endif
// One lane per normalized head. Rotate only the first eight split-half pairs.
__device__ void normalize(float *x,const float *weight,int width,int pos){
    const float freq[8]={1.f,0.1333521455526352f,0.017782794311642647f,0.0023713738191872835f,
        0.0003162277862429619f,4.216965317027643e-05f,5.62341347176698e-06f,7.498942409256415e-07f};
    float sum=0.f;
    for(int i=0;i<width;++i) sum+=x[i]*x[i];
    float scale=1.f/sqrtf(sum/width+1.e-6f);
    for(int i=0;i<width;++i) x[i]=x[i]*scale*(1.f+weight[i]);
    for(int i=0;i<8;++i){
        float s,c,a=x[i],b=x[i+8];sincosf(pos*freq[i],&s,&c);
        x[i]=a*c-b*s;x[i+8]=b*c+a*s;
    }
}
// Rank by descending numeric score, ascending group ID (including signed-zero ties).
__device__ bool selected(const float *s,int count,int i){
    if(count<=512) return true;
    int rank=0;
    for(int j=0;j<count;++j) rank+=(s[j]>s[i] || (s[j]==s[i] && j<i));
    return rank<512;
}
}
using namespace indexed;
// Uniform ABI: model, cache, result, first row, exclusive end or control ID.
extern "C" __global__ void lf_append(const Weights *p,Cache *c,Trace *,unsigned start,unsigned end LF_LIVE){
    int i=start+blockIdx.x,j=threadIdx.x;
    if(i>=end) return;
    c->k[i][j]=LF_PROJECT(p->k+8*j,i);
    c->v[i][j]=LF_PROJECT(p->v+8*j,i);
    c->raw[i][j]=LF_PROJECT(p->index+8*(512+j),i);
    __syncthreads();
    if(j<2) normalize(c->k[i]+64*j,p->kn,64,i);
}
extern "C" __global__ void lf_group(const Weights *p,Cache *c,Trace *,unsigned start,unsigned end){
    int g=start/4+blockIdx.x,j=threadIdx.x;
    if(g>=end/4) return;
    float a=0.f;
    for(int i=0;i<4;++i) a+=c->raw[4*g+i][j];
    c->group[g][j]=a*0.25f;
    __syncthreads();
    if(j==0) normalize(c->group[g],p->ik,128,4*g);
}
extern "C" __global__ void lf_select(const Weights *p,Cache *c,Trace *r,unsigned mode,unsigned n LF_LIVE){
    const int j=threadIdx.x,b=n/4;
    __shared__ int keep[1056];
    for(int i=j;i<512;i+=256) r->iq[i]=LF_PROJECT(p->index+8*i,n-1);
    __syncthreads();
    if(j<4) normalize(r->iq+j*128,p->iq,128,n-1);
    __syncthreads();
    for(int i=j;i<b;i+=256){
        float score=0.f;
        for(int h=0;h<4;++h){
            float a=0.f;
            for(int d=0;d<128;++d) a+=r->iq[128*h+d]*c->group[i][d];
            score+=isfinite(a)?fmaxf(a,0.f):__int_as_float(0x7fc00000);
        }
        float value=score/sqrtf(128.f);
        if(mode==1) value=i<512?-0.f:0.f;
        if(mode==2) value=i==512?__int_as_float(0x3f800001):1.f;
        if(mode==3 && i==0) value=__int_as_float(0x7fc00000);
        r->scores[i]=value;
    }
    __syncthreads();
    for(int i=j;i<b;i+=256)keep[i]=selected(r->scores,b,i);
    __syncthreads();
    if(j==0){
        int at=0;
        for(int i=0;i<b;++i){
            if(!isfinite(r->scores[i])){r->rows[0]=-1.f;return;}
            if(keep[i]) for(int d=0;d<4;++d)r->rows[at++]=4*i+d;
        }
        for(int i=4*b;i<n;++i)r->rows[at++]=i;
    }
}
extern "C" __global__ void lf_attend(const Weights *p,Cache *c,Trace *r,unsigned,unsigned n LF_LIVE){
    const int h=blockIdx.x,j=threadIdx.x,off=h*64,seg=(h/8)*64;
    const int count=min(n/4,512u)*4+n%4;
    float *q=r->q+off,*prob=r->prob+h*count;
    if(r->rows[0]<0.f)return;
    if(j<64){
        q[j]=LF_PROJECT(p->qg+8*(128*h+j),n-1);
        r->gate[off+j]=LF_PROJECT(p->qg+8*(128*h+64+j),n-1);
    }
    __syncthreads();
    if(j==0) normalize(q,p->qn,64,n-1);
    __syncthreads();
    for(int i=j;i<count;i+=256){
        const float *k=c->k[(int)r->rows[i]]+seg;float a=0.f;
        for(int d=0;d<64;++d)a+=q[d]*k[d];
        prob[i]=a*0.125f;
    }
    __syncthreads();
    if(j==0){
        float peak=prob[0],sum=0.f;
        for(int i=1;i<count;++i)peak=fmaxf(peak,prob[i]);
        for(int i=0;i<count;++i){prob[i]=expf(prob[i]-peak);sum+=prob[i];}
        for(int i=0;i<count;++i)prob[i]/=sum;
    }
    __syncthreads();
    if(j<64){
        float a=0.f;
        for(int i=0;i<count;++i)a+=prob[i]*c->v[(int)r->rows[i]][seg+j];
        r->attended[off+j]=a;r->gated[off+j]=a/(1.f+expf(-r->gate[off+j]));
    }
}
extern "C" __global__ void lf_output(const Weights *p,Cache *,Trace *r,unsigned,unsigned){
    int j=threadIdx.x;float acc=0.f;
    for(int d=0;d<1024;++d)acc+=p->out[j*1024+d]*r->gated[d];
    r->output[j]=acc;
}
#undef LF_PROJECT
