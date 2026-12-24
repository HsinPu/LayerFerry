// Tiny MoE lab: one block per row. Each output slot owns disjoint storage.
namespace mixture {
struct Params {
    float router[32][8], pair[32][256][8], down[32][8][128];
    float sg[128][8], su[128][8], sd[8][128], scale[8];
    float x[73][8];
};
struct Frame {
    float logits[32], prob[32], top[9], mass[8], den, weights[8];
    float gate[9][128], up[9][128], product[9][128], down[9][8];
    float shared_logit, scale, shared[8], routed[8], output[8];
};
static_assert(sizeof(Params)==406560+73*32 && sizeof(Frame)==14576,"MoE ABI");
// Captured independent CPU reference logits: position 2187 layer 2 and M=4151 layer 1.
__device__ const unsigned boundary[2][32]={
{1001616804,976760814,3180102719,1008666112,1005245320,1019095795,1017465063,3148293577,1016896354,1021450850,3165890316,3159773130,1017129987,1025483305,1017130026,1018445839,1007847675,1012312784,1029995106,3140500564,1010621019,1020947813,3171254221,1009102651,3142719300,3172074153,987071436,1003512842,3157543263,3166161853,3144187664,3159798205},
{3169973004,3161283946,3172007654,3155462652,3170158945,1002143590,1024157634,3170891383,3177654918,3164265832,1028377321,1002143699,969337344,3141534671,3157508300,1028681785,3162510354,3175541052,3158796296,3166454998,3161321778,3171928373,3173791456,3168247562,3135704536,1024036019,3172338364,3158653433,1017746073,3179752990,1009728984,3173296626}};
__device__ float sum_products(const float *a,const float *b,int n){
    float s=0.f;
    for(int i=0;i<n;++i)s+=a[i]*b[i];
    return s;
}
__device__ bool route(Frame &r){
    float peak=r.logits[0],lanes[8]={};
    for(int i=0;i<32;++i){
        if(!isfinite(r.logits[i]))return false;
        peak=fmaxf(peak,r.logits[i]);
    }
    // Preserve eight-lane softmax and one common reciprocal before ranking.
    for(int i=0;i<32;++i){
        r.prob[i]=(float)exp((double)(r.logits[i]-peak));
        lanes[i%8]+=r.prob[i];
    }
    for(int step=4;step;step/=2)for(int i=0;i<step;++i)lanes[i]+=lanes[i+step];
    const float inv=1.f/lanes[0];
    for(int i=0;i<32;++i)r.prob[i]*=inv;
    unsigned mask=0;r.den=0.f;
    for(int s=0;s<9;++s){
        int best=-1;
        for(int i=0;i<32;++i)if(!(mask&(1u<<i)) && (best<0 || r.prob[i]>r.prob[best]))best=i;
        if(best<0)return false;
        r.top[s]=best;mask|=1u<<best;
        if(s<8){r.mass[s]=r.prob[best];r.den+=r.mass[s];}
    }
    if(!(r.den>0.f) || !isfinite(r.den))return false;
    for(int s=0;s<8;++s)r.weights[s]=r.mass[s]/r.den;
    return true;
}
}
#ifdef LF_GRAPH
extern "C" __global__ void lf_moe(const mixture::Params *p,mixture::Frame *frames,void *,unsigned start,unsigned mode LF_LIVE){
#else
extern "C" __global__ void lf_moe(const mixture::Params *p,mixture::Frame *frames,unsigned start,unsigned mode){
#endif
    const int j=threadIdx.x,row=start+blockIdx.x;
    mixture::Frame &r=frames[row];
#ifdef LF_GRAPH
    const float *x=live;
#else
    const float *x=p->x[row];
#endif
    __shared__ int valid;
    if(j<32){
        float logit=mixture::sum_products(p->router[j],x,8);
        if(mode==1 || mode==2)logit=__uint_as_float(mixture::boundary[mode-1][j]);
        if(mode==3 && j==0)logit=__uint_as_float(0x7fc00000);
        r.logits[j]=logit;
    }
    __syncthreads();
    if(j==0){valid=mixture::route(r);if(!valid)r.top[0]=-1.f;}
    __syncthreads();
    if(!valid || mode)return;
    for(int i=j;i<9*128;i+=256){
        int s=i/128,d=i%128,id=s==8?0:(int)r.top[s];
        float g=mixture::sum_products(s==8?p->sg[d]:p->pair[id][d],x,8);
        float u=mixture::sum_products(s==8?p->su[d]:p->pair[id][128+d],x,8);
        r.gate[s][d]=g;r.up[s][d]=u;r.product[s][d]=g/(1.f+expf(-g))*u;
    }
    __syncthreads();
    if(j<72){
        int s=j/8,d=j%8,id=s==8?0:(int)r.top[s];
        r.down[s][d]=mixture::sum_products(s==8?p->sd[d]:p->down[id][d],r.product[s],128);
    }
    if(j==0){r.shared_logit=mixture::sum_products(p->scale,x,8);r.scale=1.f/(1.f+expf(-r.shared_logit));}
    __syncthreads();
    if(j<8){
        float a=0.f;for(int s=0;s<8;++s)a+=r.down[s][j]*r.weights[s];
        r.routed[j]=a;r.shared[j]=r.down[8][j]*r.scale;r.output[j]=a+r.shared[j];
    }
}
