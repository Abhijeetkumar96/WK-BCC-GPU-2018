# CUDA Compiler and Flags
NVCC := nvcc
CUDAFLAGS := -arch=sm_89 -std=c++17 -O3 
INCLUDES := -I./include
LIBS := 

# Directories
SRC_DIR := src
OBJ_DIR := build
BIN_DIR := bin
INCLUDE_DIR := include

# Source files and object files
CUDA_SOURCES := main.cu $(wildcard $(SRC_DIR)/graph/*.cu) $(wildcard $(SRC_DIR)/sampling/*.cu) $(wildcard $(SRC_DIR)/utility/*.cu) $(wildcard $(SRC_DIR)/cuda_bcc/*.cu)
OBJECTS := $(addprefix $(OBJ_DIR)/,$(notdir $(CUDA_SOURCES:.cu=.o)))
TARGET := $(BIN_DIR)/main

# Default target
all: $(TARGET)

# Create build directory
$(OBJ_DIR):
	@mkdir -p $(OBJ_DIR)

# Create bin directory
$(BIN_DIR):
	@mkdir -p $(BIN_DIR)

# Link executable
$(TARGET): $(OBJECTS) | $(BIN_DIR)
	@echo "Linking $@..."
	$(NVCC) $(CUDAFLAGS) $(OBJECTS) -o $@ $(LIBS)
	@echo "Build complete: $@"

# Compile CUDA source files
$(OBJ_DIR)/%.o: %.cu | $(OBJ_DIR)
	@echo "Compiling $<..."
	$(NVCC) $(CUDAFLAGS) $(INCLUDES) -c $< -o $@

$(OBJ_DIR)/%.o: $(SRC_DIR)/graph/%.cu | $(OBJ_DIR)
	@echo "Compiling $<..."
	$(NVCC) $(CUDAFLAGS) $(INCLUDES) -c $< -o $@

$(OBJ_DIR)/%.o: $(SRC_DIR)/sampling/%.cu | $(OBJ_DIR)
	@echo "Compiling $<..."
	$(NVCC) $(CUDAFLAGS) $(INCLUDES) -c $< -o $@

$(OBJ_DIR)/%.o: $(SRC_DIR)/utility/%.cu | $(OBJ_DIR)
	@echo "Compiling $<..."
	$(NVCC) $(CUDAFLAGS) $(INCLUDES) -c $< -o $@

$(OBJ_DIR)/%.o: $(SRC_DIR)/cuda_bcc/%.cu | $(OBJ_DIR)
	@echo "Compiling $<..."
	$(NVCC) $(CUDAFLAGS) $(INCLUDES) -c $< -o $@

# Clean build artifacts
clean:
	@echo "Cleaning build artifacts..."
	rm -rf $(OBJ_DIR)
	rm -f $(TARGET)
	@echo "Clean complete"

# Run the executable
run: $(TARGET)
	@echo "Running $(TARGET)..."
	./$(TARGET)

# Help target
help:
	@echo "CUDA Project Makefile"
	@echo "====================="
	@echo "Targets:"
	@echo "  make          - Build the project (default)"
	@echo "  make clean    - Remove build artifacts"
	@echo "  make run      - Build and run the executable"
	@echo "  make help     - Display this help message"
	@echo ""
	@echo "Compiler: $(NVCC)"
	@echo "CUDA Flags: $(CUDAFLAGS)"

.PHONY: all clean run help
