CXX      := g++
CXXFLAGS := -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -pthread
TARGET   := life_cycles
SEARCH   := life_search
SHIPS    := ship_search
SOUP     := soup_mine

.PHONY: all clean test

all: $(TARGET) $(SEARCH) $(SHIPS) $(SOUP)

$(TARGET): life_cycles.cpp decompose.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

$(SEARCH): life_search.cpp decompose.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

$(SHIPS): ship_search.cpp decompose.hpp
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $<

$(SOUP): soup_mine.cpp decompose.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test: $(TARGET) $(SEARCH) $(SHIPS) $(SOUP)
	./$(TARGET) 2x2 --infinite --summary --verify
	./$(TARGET) 4x2 --infinite --summary --verify
	./$(TARGET) 3x3 --infinite --summary --verify
	./$(TARGET) 4x3 --infinite --summary --verify
	./$(TARGET) 3x4 --infinite --summary --verify
	./$(TARGET) 4x4 --infinite --summary --verify
	./$(TARGET) 5x3 --infinite --summary --verify
	./$(TARGET) 6x3 --infinite --summary --verify
	./$(TARGET) 5x4 --infinite --summary --verify
	./$(TARGET) 4x3 --bounded --summary --verify
	./$(TARGET) 5x4 --bounded --summary --verify
	./$(TARGET) 4x4 --torus --summary --verify
	./$(TARGET) 4x3 --infinite --mode=basin --summary --verify
	./$(TARGET) 4x3 --infinite --symmetry --summary --verify
	./$(SEARCH) --self-test
	./$(SEARCH) 6x6 -p 1 --summary
	./$(SEARCH) 6x6 -p 2 --summary
	./$(SEARCH) 6x6 -p 4 --summary
	./$(SEARCH) 6x6 -p 2 --up-to
	./$(SEARCH) 8x8 -p 5 --sym=d4 --summary
	./$(SEARCH) 13x13 -p 3 --sym=d4 --summary
	./$(SEARCH) 4x3 -p 4 --offset 1,1 --summary
	./$(SEARCH) 8x8 -p 4 --offset 2,0 --up-to
	./$(SEARCH) 8x8 -p 4 --offset 1,1 --up-to
	./$(SHIPS) --self-test
	./$(SHIPS) -p 4 --dx 2 -w 7 --sym=glide --max-len 12 --beam 50000 --summary
	./$(SHIPS) -p 3 --dx 1 -w 12 --sym=even --max-len 18 --beam 50000 --summary
	./$(SOUP) -n 5000 --sym=all --summary
	./$(TARGET) 3x3 --spaceships --summary
	./$(TARGET) 5x4 --spaceships --summary
	./$(TARGET) 5x4 --spaceships --up-to
	./$(TARGET) 5x5 --infinite --up-to
	./$(TARGET) 4x4 --infinite --static-only --summary
	./$(TARGET) 4x4 --infinite --cycles-only --summary
	./$(TARGET) 4x3 --infinite --no-prune --summary --verify

clean:
	rm -f $(TARGET) $(SEARCH) $(SHIPS) $(SOUP)
