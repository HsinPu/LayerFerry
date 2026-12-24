// Fixed, independently frozen Y07 inputs. No token loop or inference entry point.
namespace edge {
constexpr int vocab=248320;
struct Mix {float gamma[32], down[4][32], up[32][4], inject[4][32];};
struct Operand {float x[32], y[8];};
struct Inputs {
    unsigned long long mul[3], sizes[16], offsets[16];
    unsigned ids[10];
    unsigned short embed[vocab][8], head[vocab][8], table[9216];
    Mix sites[17]; Operand hc[153];
    float key[32][16], value[8][16], kn[32], qn[32], cn[32], kernel[32][4];
    float ple[20][32], final_x[9][32];
};
struct Trace {
    float embed[10][32], mixed[153][8], gate[153][4], residual[153][32];
    float window[20][3], rows[20][16], bits[20][16], gates[20][4];
    float input[20][32], history[20][9][32], output[20][32], hidden[9][8];
};
static_assert(sizeof(Inputs)==8024928 && sizeof(Trace)==14944*4,"edge ABI");
__device__ float decode(unsigned short v){return __uint_as_float((unsigned)v<<16);}
__device__ float logistic(float z){return 1.f/(1.f+expf(-z));}
__device__ float linear(const float *x,const float *w,int n){
    float sum=0.f;for(int i=0;i<n;i++) sum+=x[i]*w[i];return sum;
}
__device__ void norm(const float *x,const float *gamma,float *out){
    for(int start=0;start<32;start+=8){
        float inv=1.f/sqrtf(linear(x+start,x+start,8)*0.125f+1.e-6f);
        for(int j=start;j<start+8;j++) out[j]=x[j]*inv*(1.f+gamma[j]);
    }
}
__device__ void mix(const Mix &m,const float *x,float *hidden,float *n){
    norm(x,m.gamma,n);float latent[4];
    for(int j=0;j<4;j++){
        float z=linear(n,m.down[j],32)*0.25f;
        latent[j]=z*logistic(z);
    }
    for(int j=0;j<8;j++){
        float v=0.f;
        for(int i=j;i<32;i+=8)v+=n[i]*logistic(linear(latent,m.up[i],4));
        hidden[j]=v*0.25f;
    }
}
}
// All entry points share: input, trace, scratch (one logits row + ID), start, count.
extern "C" __global__ void lf_edges(const edge::Inputs *p,edge::Trace *r,float *,unsigned,unsigned){
    int i=threadIdx.x;
    if(i<10)for(int j=0;j<32;j++)r->embed[i][j]=edge::decode(p->embed[p->ids[i]][j%8]);
    float n[32];
    if(i<153){
        const edge::Mix &m=p->sites[i/9];const edge::Operand &v=p->hc[i];
        edge::mix(m,v.x,r->mixed[i],n);
        for(int lane=0;lane<4;lane++){
            float gate=i<144?2.f*edge::logistic(edge::linear(n,m.inject[lane],32)*0.25f):0.f;
            r->gate[i][lane]=gate;
            for(int j=0;j<8;j++){
                int d=lane*8+j;
                r->residual[i][d]=i<144?v.x[d]+gate*v.y[j]:0.f;
            }
        }
    }
    if(i<9)edge::mix(p->sites[16],p->final_x[i],r->hidden[i],n);
}
extern "C" __global__ void lf_ple(const edge::Inputs *p,edge::Trace *r,float *,unsigned start,unsigned count){
    // Two independent sequences. The previous nine normalized inputs live on device.
    const int base=threadIdx.x*10;
    for(unsigned t=start;t<start+count;t++){
        int i=base+t;unsigned a=p->ids[t],b=t?p->ids[t-1]:248044;
        unsigned c=(t>=2 && b!=248044)?p->ids[t-2]:248044;
        r->window[i][0]=a;r->window[i][1]=b;r->window[i][2]=c;
        unsigned long long pair=a*p->mul[0]^b*p->mul[1],triple=pair^(c*p->mul[2]);
        float e[16],key[32],query[32],u[32],v[8],gated[32];
        for(int h=0;h<16;h++){
            int row=p->offsets[h]+(h<8?pair:triple)%p->sizes[h];
            r->rows[i][h]=row;r->bits[i][h]=p->table[row];e[h]=edge::decode(p->table[row]);
        }
        for(int j=0;j<32;j++)u[j]=edge::linear(e,p->key[j],16);
        for(int j=0;j<8;j++)v[j]=edge::linear(e,p->value[j],16);
        edge::norm(u,p->kn,key);edge::norm(p->ple[i],p->qn,query);
        for(int l=0;l<4;l++){
            float s=edge::linear(key+8*l,query+8*l,8)/sqrtf(8.f);
            float g=edge::logistic(s==0.f?0.f:copysignf(sqrtf(fmaxf(fabsf(s),1.e-6f)),s));
            r->gates[i][l]=g;for(int j=0;j<8;j++)gated[8*l+j]=g*v[j];
        }
        edge::norm(gated,p->cn,r->input[i]);
        for(int j=0;j<32;j++){
            float z=0.f;
            for(int k=0;k<4;k++){
                int pos=(int)t-9+3*k;
                if(pos>=0)z+=p->kernel[j][k]*r->input[base+pos][j];
            }
            for(int k=0;k<9;k++){
                int pos=(int)t-8+k;
                r->history[i][k][j]=pos<0?0.f:r->input[base+pos][j];
            }
            r->output[i][j]=p->ple[i][j]+(gated[j]+z*edge::logistic(z));
        }
    }
}
extern "C" __global__ void lf_head(const edge::Inputs *p,edge::Trace *r,float *scores,unsigned row,unsigned){
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=edge::vocab)return;
    float sum=0.f;
    for(int j=0;j<8;j++)sum+=r->hidden[row][j]*edge::decode(p->head[id][j]);
    scores[id]=sum;
}
extern "C" __global__ void lf_greedy(const edge::Inputs *,edge::Trace *,float *scores,unsigned,unsigned){
    __shared__ unsigned ids[256];unsigned j=threadIdx.x,best=j;
    for(int k=j+256;k<edge::vocab;k+=256)if(scores[k]>scores[best])best=k;
    ids[j]=best;__syncthreads();
    if(j==0){
        for(int i=1;i<256;i++){
            unsigned k=ids[i];
            if(scores[k]>scores[best] || (scores[k]==scores[best] && k<best))best=k;
        }
        scores[edge::vocab]=best;
    }
}
