# neon/Makefile
#
# Build the NEON shared library for Python on Apple Silicon Mac.
#
# Usage:
#   cd image_pipeline/neon
#   make          <- build libneon_filters.dylib
#   make test     <- build and run the C++ unit test
#   make clean    <- remove build artifacts
#
# COMPILER FLAGS EXPLAINED:
#   -std=c++17      : C++17 standard (needed for structured bindings etc.)
#   -O2             : optimise (NEON intrinsics are most effective with -O2/-O3)
#   -march=native   : use all CPU features, including NEON on Apple Silicon
#   -shared         : build a shared library (.dylib on macOS, .so on Linux)
#   -fPIC           : position-independent code (required for shared libraries)
#   -Wall -Wextra   : enable most warnings

CXX      := clang++
CXXFLAGS := -std=c++17 -O2 -march=native -Wall -Wextra -fPIC
LDFLAGS  := -shared

SRCS     := neon_filters.cpp python_bridge.cpp
LIB      := libneon_filters.dylib
TEST_SRC := test_neon.cpp
TEST_BIN := test_neon

.PHONY: all test clean

all: $(LIB)

$(LIB): $(SRCS) neon_filters.hpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(SRCS) -o $(LIB)
	@echo "Built $(LIB)"
	@echo "NEON available: run 'python3 -c \"import ctypes; lib=ctypes.CDLL(\\\"./$(LIB)\\\"); print(lib.neon_available())\"'"

test: $(LIB) $(TEST_SRC)
	$(CXX) $(CXXFLAGS) $(TEST_SRC) neon_filters.cpp -o $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -f $(LIB) $(TEST_BIN) *.o
