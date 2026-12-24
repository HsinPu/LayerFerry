// Bounded Tiny lab: device feedback, no host-generated next-token inputs.
#define LF_GRAPH 1
#define LF_LIVE ,const float *live
#include "gdn.cu"
#include "qsa.cu"
#include "moe.cu"
#include "edges.cu"
namespace graph {
struct Model {
    unsigned long long mul[3], sizes[16], offsets[16];
    unsigned short embed[248320][8], head[248320][8], table[9216];
    edge::Mix sites[17];
    float key[32][16],value[8][16],kn[32],qn[32],cn[32],kernel[32][4];
};
struct Link {float input[8],gate[4],output[8],ids[8],mass[8],selected;};
struct History {float conv[9][32];unsigned prev[2];};
static_assert(sizeof(Model)==7996696 && sizeof(Link)==148 && sizeof(History)==1160,"graph ABI");
}
// token[0] starts at 42; subsequent values are copied from the GPU greedy result.
extern "C" __global__ void graph_embed(const graph::Model *p,float *x,const float *token,unsigned,unsigned){
    unsigned i=threadIdx.x;
    float raw=token[0];
    if(!(raw>=0.f && raw<edge::vocab) || truncf(raw)!=raw){x[i]=__int_as_float(0x7fc00000);return;}
    x[i]=edge::decode(p->embed[(unsigned)raw][i%8]);
}
extern "C" __global__ void graph_ple(const graph::Model *p,float *x,graph::History *s,unsigned pos,unsigned,float *rows){
    // rows[16] is a dedicated device-to-device copy of this step's token.
    const unsigned id=(unsigned)rows[16];
    unsigned last=pos?s->prev[0]:248044,older=pos?s->prev[1]:248044;
    unsigned long long pair=(id*p->mul[0])^(last*p->mul[1]);
    unsigned long long triple=pair^(older*p->mul[2]);
    float e[16],key[32],query[32],u[32],v[8],gated[32];
    for(int h=0;h<16;h++){
        unsigned row=p->offsets[h]+(h<8?pair:triple)%p->sizes[h];
        rows[h]=row;e[h]=edge::decode(p->table[row]);
    }
    for(int j=0;j<32;j++)u[j]=edge::linear(e,p->key[j],16);
    for(int j=0;j<8;j++)v[j]=edge::linear(e,p->value[j],16);
    edge::norm(u,p->kn,key);edge::norm(x,p->qn,query);
    for(int l=0;l<4;l++){
        float score=edge::linear(key+8*l,query+8*l,8)/sqrtf(8.f);
        float g=edge::logistic(score==0.f?0.f:copysignf(sqrtf(fmaxf(fabsf(score),1.e-6f)),score));
        for(int j=0;j<8;j++)gated[8*l+j]=g*v[j];
    }
    edge::norm(gated,p->cn,u);
    for(int j=0;j<32;j++){
        float z=0.f;
        for(int k=0;k<3;k++)z+=p->kernel[j][k]*s->conv[3*k][j];
        z+=p->kernel[j][3]*u[j];
        for(int k=0;k<8;k++)s->conv[k][j]=s->conv[k+1][j];
        s->conv[8][j]=u[j];
        x[j]+=gated[j]+z*edge::logistic(z);
    }
    s->prev[0]=id;s->prev[1]=id==248044?248044:last;
}
extern "C" __global__ void graph_mix(const graph::Model *p,const float *x,graph::Link *link,unsigned site,unsigned){
    float n[32];const edge::Mix &m=p->sites[site];
    edge::mix(m,x,link->input,n);
    for(int i=0;i<4;i++)link->gate[i]=2.f*edge::logistic(edge::linear(n,m.inject[i],32)*0.25f);
}
extern "C" __global__ void graph_add(const void *frame,const float *x,float *next,unsigned kind,unsigned,graph::Link *link){
    const int i=threadIdx.x;
    const float *y;
    if(kind==0)y=static_cast<const Frame*>(frame)->output;
    else if(kind==1){
        const indexed::Trace *r=static_cast<const indexed::Trace*>(frame);y=r->output;
        if(i==0)link->selected=r->rows[0];
    }else{
        const mixture::Frame *r=static_cast<const mixture::Frame*>(frame);y=r->output;
        if(i<8){link->ids[i]=r->top[i];link->mass[i]=r->weights[i];}
    }
    if(i<8)link->output[i]=y[i];
    next[i]=x[i]+link->gate[i/8]*y[i%8];
}
extern "C" __global__ void graph_hidden(const graph::Model *p,const float *x,float *hidden,unsigned,unsigned){
    float n[32];edge::mix(p->sites[16],x,hidden,n);
}
extern "C" __global__ void graph_logits(const graph::Model *p,const float *hidden,float *logits,unsigned,unsigned){
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=edge::vocab)return;
    float sum=0.f;for(int i=0;i<8;i++)sum+=hidden[i]*edge::decode(p->head[id][i]);
    logits[id]=sum;
}
// Test-only intervention after the real LM projection, before the ordinary greedy reduction.
extern "C" __global__ void graph_stop_score(const void*,const void*,float *scores,unsigned id,unsigned){
    if(id==248044 || id==248046) scores[id]=1000000.f;
}
