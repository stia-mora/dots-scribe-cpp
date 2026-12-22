#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <string>
#include <io.h>
#include <fcntl.h>

// The audio-only Thinker uses the same sequential positions as Qwen3 MoE.
// Input consists of interleaved text and audio embeddings in float32.
int main(int argc, char **argv) {
    if (argc != 5) return 1;
    int cpu = std::atoi(argv[1]), ctx = std::atoi(argv[2]);
    int n = std::atoi(argv[3]), threads = std::atoi(argv[4]);
    if (n <= 0 || n >= ctx || ctx>65536 || cpu<0 || cpu>48 || threads<1) return 2;
    _setmode(_fileno(stdin), _O_BINARY);
    ggml_backend_load_all_from_path("bin");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev || !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) return 4;
    std::string pattern = "^blk\\.(";
    for (int i=0; i<cpu; ++i) pattern += (i?"|":"")+std::to_string(i);
    pattern += ")\\.ffn_.*_exps\\.weight$";
    llama_model_tensor_buft_override rules[] = {
        {pattern.c_str(),ggml_backend_dev_buffer_type(dev)}, {nullptr,nullptr}
    };
    if (cpu) mp.tensor_buft_overrides = rules;
    auto model = llama_model_load_from_file("models/thinker.gguf",mp);
    if (!model || llama_model_n_embd(model)!=2048) return 5;
    auto cp = llama_context_default_params();
    cp.n_ctx=ctx; cp.n_batch=512; cp.n_ubatch=256;
    cp.n_threads=threads; cp.n_threads_batch=threads;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto state=llama_init_from_model(model,cp);
    if (!state) return 6;
    puts("READY"); fflush(stdout);
    while(fread(&n,sizeof(int),1,stdin)==1 && n>0) {
    if(n>=ctx) return 2;
    std::vector<float> data(size_t(n)*2048);
    if (fread(data.data(),sizeof(float),data.size(),stdin)!=data.size()) return 3;
    llama_memory_clear(llama_get_memory(state),true);
    for (int i=0; i<n; i+=512) {
        llama_batch b{};
        b.n_tokens=std::min(512,n-i);
        b.embd=data.data()+size_t(i)*2048;
        std::vector<int8_t> want(b.n_tokens,0);
        want.back()=1; b.logits=want.data();
        if (llama_decode(state,b)!=0) return 7;
        fprintf(stderr,"prompt %d/%d\n",i+b.n_tokens,n);
    }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    int status=9;
    for (int i=n;i<ctx;++i) {
        auto scores=llama_get_logits_ith(state,-1);
        if (!scores) return 10;
        llama_token id=std::max_element(scores,scores+nv)-scores;
        if (id==151645 || id==151643) {status=0; break;}
        printf("%d\n",id); fflush(stdout);
        llama_batch b{}; b.n_tokens=1; b.token=&id;
        if (llama_decode(state,b)!=0) return 8;
    }
    printf("END %d\n",status); fflush(stdout);
    }
    llama_free(state);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
