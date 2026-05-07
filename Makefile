# wikipedia-slugs/Makefile
# Detect OS and Architecture
UNAME_S := $(shell uname -s)
HAS_CURL := $(shell command -v curl-config > /dev/null && echo 1 || echo 0)
HAS_BLAS := 0
BLAS_LIBS :=
CFLAGS := -O3 -std=c11 -Wall -Wextra -I./vendor/llama.cpp/include -I./vendor/llama.cpp/ggml/include
LIBS :=

# Platform specific logic
ifeq ($(UNAME_S),Darwin)
	HAS_BLAS = 1
	BLAS_LIBS = -framework Accelerate
	CFLAGS += -DHAS_ACCELERATE -Wno-deprecated-declarations
else ifeq ($(UNAME_S),Linux)
	HAS_BLAS = $(shell pkg-config --exists openblas && echo 1 || echo 0)
	ifeq ($(HAS_BLAS),1)
		BLAS_LIBS = $(shell pkg-config --libs openblas) -llapack
		CFLAGS += $(shell pkg-config --cflags openblas)
	endif
else ifneq (,$(filter MSYS% MINGW% CYGWIN% UCRT%, $(UNAME_S)))
	# Windows/MSYS2 with UCRT64 or MINGW64 toolchain.
	# Force 64-bit off_t / st_size so files >2GB (the 5GB FAISS) work.
	CFLAGS += -D_FILE_OFFSET_BITS=64
	HAS_BLAS = $(shell pkg-config --exists openblas && echo 1 || echo 0)
	ifeq ($(HAS_BLAS),1)
		# OpenBLAS on MSYS2 ships LAPACK fortran symbols inside libopenblas.
		BLAS_LIBS = $(shell pkg-config --libs openblas)
		CFLAGS += $(shell pkg-config --cflags openblas)
	endif
endif

# Feature Flags
ifeq ($(HAS_CURL),1)
	CFLAGS += -DHAS_CURL $(shell curl-config --cflags)
	LIBS += $(shell curl-config --libs)
endif
ifeq ($(HAS_BLAS),1)
	CFLAGS += -DHAS_BLAS
	LIBS += $(BLAS_LIBS)
endif

# llama.cpp produces shared libs; rpath so the binary finds them at runtime.
LLAMA_BUILD := vendor/llama.cpp/build
LLAMA_LIB_DIR := $(LLAMA_BUILD)/bin
ifeq ($(UNAME_S),Darwin)
	RPATH := -Wl,-rpath,@executable_path/../$(LLAMA_LIB_DIR)
else ifeq ($(UNAME_S),Linux)
	# $$ORIGIN is escaped for Make; the literal $ORIGIN is what ld.so reads.
	RPATH := -Wl,-rpath,'$$ORIGIN/../$(LLAMA_LIB_DIR)'
else
	# Windows has no rpath; we copy the DLLs next to slugs.exe in the recipe.
	RPATH :=
endif
LIBS += -L$(LLAMA_LIB_DIR) $(RPATH) -lllama -lggml -lggml-base -lggml-cpu

# Pick the right shared-lib extension for this platform, and decide whether
# we need to copy DLLs alongside the binary (Windows has no rpath). Define
# these BEFORE any rule appears -- some Make versions otherwise treat the
# tab-indented assignments as part of the preceding rule's recipe.
ifeq ($(UNAME_S),Darwin)
	LLAMA_SHLIB := $(LLAMA_LIB_DIR)/libllama.dylib
	POST_BUILD := true
	LLAMA_CMAKE_BLAS := $(HAS_BLAS)
else ifneq (,$(filter MSYS% MINGW% CYGWIN% UCRT%, $(UNAME_S)))
	LLAMA_SHLIB := $(LLAMA_LIB_DIR)/libllama.dll
	POST_BUILD := cp -u $(LLAMA_LIB_DIR)/*.dll bin/ 2>/dev/null || true
	# cmake's FindBLAS doesn't autodetect MSYS2's openblas; disable in llama.cpp.
	LLAMA_CMAKE_BLAS := 0
else
	LLAMA_SHLIB := $(LLAMA_LIB_DIR)/libllama.so
	POST_BUILD := true
	LLAMA_CMAKE_BLAS := $(HAS_BLAS)
endif

# Targets
all: bin/slugs

bin/slugs: slugs.c $(LLAMA_SHLIB)
	@mkdir -p bin
	$(CC) $(CFLAGS) slugs.c -o bin/slugs $(LIBS) -lm -lpthread
	@$(POST_BUILD)

$(LLAMA_SHLIB):
	@mkdir -p vendor/model vendor/data
	@if [ ! -d "vendor/llama.cpp" ]; then \
		git clone --depth=1 https://github.com/ggerganov/llama.cpp vendor/llama.cpp; \
	fi
	cmake -B $(LLAMA_BUILD) -S vendor/llama.cpp -DGGML_BLAS=$(LLAMA_CMAKE_BLAS) -DBUILD_SHARED_LIBS=ON
	cmake --build $(LLAMA_BUILD) --config Release --target llama

# Models needed at query time. ~50 MB MiniLM (encoder) + ~400 MB Qwen (reasoner).
download-models:
	@mkdir -p vendor/model
	@if [ ! -f "vendor/model/minilm.gguf" ]; then \
		curl -L "https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF/resolve/main/all-MiniLM-L6-v2-ggml-model-f16.gguf" -o vendor/model/minilm.gguf; \
	fi
	@if [ ! -f "vendor/model/qwen.gguf" ]; then \
		curl -L "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf" -o vendor/model/qwen.gguf; \
	fi

# txtai-wikipedia 5GB FAISS embeddings + 4GB SQLite documents (for slug list).
# Both are large — only run this when you actually want to build a real index.
download-data:
	@mkdir -p vendor/data
	@if [ ! -f "vendor/data/embeddings" ]; then \
		curl -L "https://huggingface.co/NeuML/txtai-wikipedia/resolve/main/embeddings" -o vendor/data/embeddings; \
	fi
	@if [ ! -f "vendor/data/documents" ]; then \
		curl -L "https://huggingface.co/NeuML/txtai-wikipedia/resolve/main/documents" -o vendor/data/documents; \
	fi

# Optional encoder for the FAISS-path index (matches what built txtai's vectors).
download-e5:
	@mkdir -p vendor/model
	@if [ ! -f "vendor/model/e5-base.gguf" ]; then \
		curl -L "https://huggingface.co/mradermacher/e5-base-GGUF/resolve/main/e5-base.Q8_0.gguf" -o vendor/model/e5-base.gguf; \
	fi

# Backwards-compat alias.
download: download-models

clean:
	rm -rf bin/ $(LLAMA_BUILD)
