// CPU inference for a (3,6)-regular BB component. Default 72 data nodes.
// Ordered adjacency and single-precision operations match MinSumBPDecoder.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
using u8 = uint8_t;
#ifndef BB_LENGTH
#define BB_LENGTH 72
#endif
constexpr int N=BB_LENGTH, M=N/2, E=N*3;

// One check type encodes its syndrome and its histogram of six leave-one-out counts.
// Each incident variable has two other checks. Their sum is in {0,1,2}.
static inline void lookup(const int* var, const int* adj, const u8* syn,
                          const float* lut, float* prior) {
    int weight[N], type[M];
    for(int i=0;i<N;i++)
        weight[i]=syn[adj[3*i]/6]+syn[adj[3*i+1]/6]+syn[adj[3*i+2]/6];
    for(int c=0;c<M;c++){
        int a=0,b=0;
        for(int j=0;j<6;j++){
            int k=weight[var[c*6+j]]-syn[c];
            a+=(k==0); b+=(k==1);
        }
        type[c]=syn[c]*28+a*(15-a)/2+b;
    }
    for(int i=0;i<N;i++) {
        int a=type[adj[3*i]/6],b=type[adj[3*i+1]/6],c=type[adj[3*i+2]/6];
        if(a>b) std::swap(a,b);
        if(b>c) std::swap(b,c);
        if(a>b) std::swap(a,b);
        // Rank nondecreasing triples in colexicographic order.
        prior[i]=lut[c*(c+1)*(c+2)/6+b*(b+1)/2+a];
    }
}

API void table_prior(int batch,const int* var,const int* adj,const u8* syn,
                     const float* lut,float* out) {
    for(int i=0;i<batch;i++)lookup(var,adj,syn+i*N,lut,out+i*N);
}

template<int W>
static inline void sweep(const int* var, float (&msg)[E][W],const float (&total)[N][W],
                         const float (&signs)[M][W]);

template<int W>
static inline void block(const int* var,const int* adj,const u8* syn,const float* prior,
                         int steps,float* ten,float* last){
    alignas(32) float msg[E][W]={},total[N][W],channel[N][W],signs[M][W];
    for(int k=0;k<W;k++){
        for(int i=0;i<N;i++) channel[i][k]=prior[k*N+i];
        for(int i=0;i<M;i++) signs[i][k]=syn[k*N+i]?-1.f:1.f;
    }
    for(int t=0;t<=steps;t++) {
        for(int i=0;i<N;i++){
            int a=adj[3*i],b=adj[3*i+1],c=adj[3*i+2];
            for(int k=0;k<W;k++)
                total[i][k]=channel[i][k]+((msg[a][k]+msg[b][k])+msg[c][k]);
        }
        if(t==steps || (ten && t==10)) {
            for(int k=0;k<W;k++)for(int i=0;i<N;i++){
                if(ten && t==10)ten[k*N+i]=total[i][k];
                if(t==steps)last[k*N+i]=total[i][k];
            }
        }
        if(t==steps)break;
        sweep<W>(var,msg,total,signs);
    }
}

// All variable totals frozen before the next check pass (flooding).
template<int W>
static inline void sweep(const int* var,float (&msg)[E][W],const float (&total)[N][W],
                         const float (&signs)[M][W]){
        for(int c=0;c<M;c++) {
            float sign[W],m1[W],m2[W],a[6][W],dir[6][W];
            for(int k=0;k<W;k++){sign[k]=signs[c][k];m1[k]=m2[k]=21.f;}
            for(int j=0;j<6;j++) {
                int e=6*c+j;
                for(int k=0;k<W;k++){
                    float d=total[var[e]][k]-msg[e][k];
                    dir[j][k]=d<0.f?-1.f:1.f;
                    sign[k]*=dir[j][k];
                    float v=std::min(20.f,std::fabs(d));
                    a[j][k]=v;
                    m2[k]=std::min(m2[k],std::max(v,m1[k]));
                    m1[k]=std::min(m1[k],v);
                }
            }
            for(int j=0;j<6;j++)for(int k=0;k<W;k++){
                float v=(a[j][k]-m1[k]<1e-9f)?m2[k]:m1[k];
                msg[6*c+j][k]=(.8f*sign[k]*dir[j][k])*v;
            }
        }
}

API void flood(int batch,const int* var,const int* adj,const u8* syn,const float* prior,
               int steps,float* ten,float* last) {
    int i=0;
    for(;i+8<=batch;i+=8)
        block<8>(var,adj,syn+i*N,prior+i*N,steps,ten?ten+i*N:nullptr,last+i*N);
    for(;i<batch;i++)
        block<1>(var,adj,syn+i*N,prior+i*N,steps,ten?ten+i*N:nullptr,last+i*N);
}
