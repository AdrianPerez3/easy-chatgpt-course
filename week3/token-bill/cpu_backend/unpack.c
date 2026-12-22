// Decode 256-element GGUF blocks from the pinned Ministral model only.
// Q4_K uses eight groups with 6-bit scales and minima. Q6_K combines
// four low and two high bits per value, then applies signed group scales.
#include <stdint.h>
#include <stdlib.h>
#include <dispatch/dispatch.h>
#include <Accelerate/Accelerate.h>
static inline void unpack4(const uint8_t *restrict w, float *restrict dst) {
    const float d=((const __fp16*)w)[0],m=((const __fp16*)w)[1];
    const uint8_t *v=w+4;
    for(int j=0;j<8;j++){
        int a=j<4?v[j]&63:((v[4+j]&15)|((v[j-4]>>6)<<4));
        int b=j<4?v[4+j]&63:((v[j+4]>>4)|((v[j]>>6)<<4));
        const uint8_t *q=w+16+32*(j/2);
        for(int i=0;i<32;i++)dst[32*j+i]=(a*d)*((q[i]>>(4*(j%2)))&15)-m*b;
    }
}
static inline void unpack6(const uint8_t *restrict w, float *restrict dst){
    float d=*(const __fp16*)(w+208);
    for(int j=0;j<8;j++){
        const uint8_t *low=w+(j/4)*64+32*(j%2), *high=w+128+32*(j/4);
        for(int k=0;k<2;k++){
           float factor=d*((int8_t*)w)[192+j*2+k];
           for(int i=k*16;i<(k+1)*16;i++){
               int q=((low[i]>>(4*((j/2)%2)))&15)|(((high[i]>>(2*(j%4)))&3)<<4);
               dst[32*j+i]=factor*(q-32);
           }
        }
    }
}
void matrix(const uint8_t *w, int kind, int rows, int cols, const float *x, int n, float *y, const int *select){
    int stride=kind==12?144:210;
    int slab=32;
    dispatch_apply((rows+slab-1)/slab, dispatch_get_global_queue(QOS_CLASS_UTILITY,0), ^(size_t b){
        int r=b*slab;
        int length=rows-r<slab?rows-r:slab;
        float *buf=x?malloc(sizeof(float)*length*cols):y+r*cols;
        if (!buf) abort();
        for(int i=0;i<length;i++){
            int idx=select?select[r+i]:r+i;
            const uint8_t *q=w+(size_t)idx*(cols/256)*stride;
            if(kind==12){
                for(int j=0;j<cols;j+=256)unpack4(q+(j/256)*144,buf+i*cols+j);
            }else{
                for(int j=0;j<cols;j+=256)unpack6(q+(j/256)*210,buf+i*cols+j);
            }
        }
        if(x){
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,length,cols,1,x,cols,buf,cols,0,y+r,rows);
            free(buf);
        }
    });
}
