// For steady-state service. Fixed connectivity, fixed positive nominal prior.
// Reuse the exact same flooding kernel used in fresh.py.
#include "flood.cpp"

static inline bool zero_syndrome(const u8* syn){
    u8 any=0;
    for(int i=0;i<M;i++)any|=syn[i];
    return any==0;
}

// Compact nontrivial syndromes into groups of eight. All-positive priors
// and all-zero syndrome imply an all-zero hard decision at every iteration.
// The fast path returns a positive sentinel in place of those logits and
// must only be used for hard decisions, never for posterior probabilities.
API void serve(int batch,const int* vz,const int* az,const int* vx,const int* ax,
               const u8* syn,float base,const float* lut,const float* learned,
               int shared,int steps,float* out) {
    for(int side=0;side<=1;side++){
        const int *v=side?vx:vz, *a=side?ax:az;
        alignas(32) float pr[8*N],result[8*N];
        u8 local[8*N];
        int ids[8],count=0;
        for(int i=0;i<batch;i++){
            const u8* row=syn+i*N;
            const u8* check=row+side*M;
            const float* raw=(learned && (!side || shared))?learned+i*N:nullptr;
            float* prior=pr+count*N;
            if(!side && lut)lookup(vz,az,row,lut,prior);
            else if(raw)std::memcpy(prior,raw,N*sizeof(float));
            else std::fill_n(prior,N,base);
            if(zero_syndrome(check) && *std::min_element(prior,prior+N)>0.f){
                std::fill_n(out+(side*batch+i)*N,N,1.f);
                continue;
            }
            ids[count]=i;
            std::memcpy(local+N*count,check,M);
            if(++count==8){
                block<8>(v,a,local,pr,steps,nullptr,result);
                for(int k=0;k<8;k++)
                    std::memcpy(out+(side*batch+ids[k])*N,result+N*k,N*sizeof(float));
                count=0;
            }
        }
        for(int k=0;k<count;k++)
            block<1>(v,a,local+k*N,pr+k*N,steps,nullptr,out+(side*batch+ids[k])*N);
    }
}
