"""Add a resident JSONL host around pinned upstream main; no model code changes.

The upstream synthesis loop, GGML and decoder stay unchanged. Only host lifecycle,
request parsing and one-line responses change. Run before the resident build.
"""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parents[1]
source = root / 'vendor/kitten-tts-2-cpp/tools/kitten-tts'
s = (source / 'main.cpp').read_text()
# Upstream commit is pinned by build_kitten_cpp.sh. Fail if anchors drift.
def once(old, new):
    global s
    if s.count(old) != 1:
        raise RuntimeError('Pinned upstream host anchor changed: ' + old[:100])
    s = s.replace(old, new, 1)

once('"--download-only","--offline"', '"--jsonl","--download-only","--offline"')
once('if(!args.count("--download-only") && !args.count("--text") && !args.count("--decode-tokens"))',
     'if(!args.count("--jsonl") && !args.count("--download-only") && !args.count("--text") && !args.count("--decode-tokens"))')
# Defer voice selection until each request, keeping identities selectable without reload.
voice_block = '''    std::string voice=get("--voice",config.value("default_voice","Bruno"));
    if(!voices.contains(voice)) throw std::runtime_error("unknown voice: "+voice);
    const auto & ref=voices.at(voice);
'''
once(voice_block, '')
# --decode-tokens is not part of the resident protocol, but keep ordinary CLI path valid.
once('''    if (args.count("--decode-tokens")) {
        auto tokens=''', '''    if (args.count("--decode-tokens")) {
        std::string voice=get("--voice",config.value("default_voice","Bruno"));
        const auto & ref=voices.at(voice);
        auto tokens=''')
load_start = s.index('    ggml_backend_load_all();llama_backend_init();')
load_end = s.index('    auto speaker=ref.at("speaker")', load_start)
model_block = s[load_start:load_end]
s = s[:load_start] + s[load_end:]
decoder_block = '''    std::unique_ptr<kitten::decoder> decoder;
    if(!args.count("--tokens-only")) decoder=std::make_unique<kitten::decoder>(assets.decoder,decoder_threads,seed);
'''
once(decoder_block, '')
# ready fires only after model and decoder construction; no inference warmup hidden here.
loop_start = model_block + decoder_block + '''    const auto base_args=args;
    const bool resident=args.count("--jsonl");
    if(resident) std::cout<<json{{"status","READY"},{"sample_rate",24000},{"voices",voices.size()}}.dump()<<std::endl;
    do {
    try {
    if(resident) {
        std::string line;
        if(!std::getline(std::cin,line)) break;
        if(line.empty()) continue;
        auto request=json::parse(line);
        if(request.value("operation", "synthesize")=="close") break;
        args=base_args;
        args["--text"]=request.at("text").get<std::string>();
        args["--voice"]=request.at("voice").get<std::string>();
        args["--output"]=request.at("output").get<std::string>();
        if(!request.value("normalize",true)) args["--no-normalize"]="1";
        else args.erase("--no-normalize");
        auto params=request.value("native_parameters",json::object());
        const std::map<std::string,std::string> native={
            {"temperature","--temperature"},{"top_k","--top-k"},
            {"top_p","--top-p"},{"min_p","--min-p"},
            {"max_new_tokens","--max-tokens"},{"preset","--preset"},
            {"seed","--seed"}};
        for(auto it=params.begin();it!=params.end();++it) {
            auto flag=native.find(it.key());
            if(flag==native.end()) throw std::runtime_error("unknown native parameter: "+it.key());
            args[flag->second]=it->is_string()?it->get<std::string>():it->dump();
        }
        seed=std::stoi(get("--seed",std::to_string(seed)));
        max_tokens=std::stoi(get("--max-tokens","1000"));
        if(max_tokens<1) throw std::runtime_error("max tokens must be positive");
    }
''' + voice_block
once('    auto gen=config.value("generation",json::object());', loop_start + '    auto gen=config.value("generation",json::object());')
once("    std::cout<<report.dump(2)<<'\\n';", '    std::cout<<report.dump()<<std::endl;')
# Keep request failures recoverable and observable to the Python host.
once('''    }
    return 0;
} catch(const std::exception & e)''', '''    }
    } catch(const std::exception & error) {
        if(!resident) throw;
        std::cout<<json{{"status","ERROR"},{"error",error.what()}}.dump()<<std::endl;
    }
    } while(resident);
    return 0;
} catch(const std::exception & e)''')
(source / 'resident.cpp').write_text(s)
cmake = source / 'CMakeLists.txt'
text=cmake.read_text()
if '# JUKEBOX_RESIDENT_HOST' not in text:
    text += '''
# JUKEBOX_RESIDENT_HOST: lifecycle/IPC host only; same model and decoder libraries.
add_executable(kitten-tts-resident resident.cpp assets.cpp)
target_include_directories(kitten-tts-resident PRIVATE ${PROJECT_SOURCE_DIR}/vendor/nlohmann)
target_link_libraries(kitten-tts-resident PRIVATE llama-common llama kitten-text kitten-decoder)
target_compile_definitions(kitten-tts-resident PRIVATE KITTEN_DEFAULT_DATA="${kitten_data}")
'''
    cmake.write_text(text)
print('Prepared resident host; no compilation, model loading or inference performed.')
