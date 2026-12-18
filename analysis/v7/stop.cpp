// Same equations as timed.cpp, but stop shots and CSS components separately.
// A free SIMD lane immediately takes the next shot. No cross-shot messages.
#include "timed.cpp"

template<int W>
static void first_match(int batch,const int* var,const int* adj,const u8* syn,
                        int cap,float base,const float* lut,const float* learned,
                        float* out,int* used) {
    alignas(32) float msg[E][W]={},total[N][W]={},channel[N][W]={},signs[M][W]={};
    int shot[W],steps[W],next=0;
    auto refill=[&](int k){
        float prior[N];
        shot[k]=-1;
        while(next<batch){
            int i=next++;
            const auto s=syn+i*N;
            if(lut)lookup(var,adj,s,lut,prior);
            else if(learned)std::memcpy(prior,learned+i*N,sizeof(prior));
            else std::fill_n(prior,N,base);
            if(zero_syndrome(s) && *std::min_element(prior,prior+N)>0.f){
                std::fill_n(out+i*N,N,1.f);
                used[i]=0;
                continue;
            }
            shot[k]=i;
            steps[k]=0;
            for(int e=0;e<E;e++)msg[e][k]=0.f;
            for(int a=0;a<N;a++)total[a][k]=channel[a][k]=prior[a];
            for(int a=0;a<M;a++)signs[a][k]=s[a]?-1.f:1.f;
            break;
        }
    };
    for(int k=0;k<W;k++)refill(k);
    for(;;){
        bool any=false;
        for(int k=0;k<W;k++)any|=shot[k]>=0;
        if(!any)break;
        sweep<W>(var,msg,total,signs);
        for(int i=0;i<N;i++){
            int a=adj[3*i],b=adj[3*i+1],c=adj[3*i+2];
            for(int k=0;k<W;k++)
                total[i][k]=channel[i][k]+((msg[a][k]+msg[b][k])+msg[c][k]);
        }
        for(int k=0;k<W;k++){
            if(shot[k]<0)continue;
            const int i=shot[k];
            ++steps[k];
            if(steps[k]<cap){
                bool good=true;
                for(int c=0;c<M;c++){
                    int parity=syn[i*N+c];
                    for(int j=0;j<6;j++)parity^=total[var[c*6+j]][k]<0.f;
                    if(parity){good=false;break;}
                }
                if(!good)continue;
            }
            for(int a=0;a<N;a++)out[i*N+a]=total[a][k];
            used[i]=steps[k];
            refill(k);
        }
    }
}

API void early(int batch,const int* vz,const int* az,const int* vx,const int* ax,
               const u8* syn,float base,const float* lut,const float* learned,
               int cap,float* out,int* used){
    for(int side=0;side<2;side++){
        const auto fn=batch>=8?first_match<8>:first_match<1>;
        fn(batch,side?vx:vz,side?ax:az,syn+side*M,cap,base,side?nullptr:lut,
           side?nullptr:learned,out+side*batch*N,used+side*batch);
    }
}
