CXX      := g++
CXXFLAGS := -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -pthread
TARGET   := life_cycles
SEARCH   := life_search
SHIPS    := ship_search
SOUP     := soup_mine
ROWS     := row_search
ENGINES  := engine_search
SUBSHIPS := find_subships
CORES    := find_cores
COMBINED := find_combinations

.PHONY: all clean test

all: $(TARGET) $(SEARCH) $(SHIPS) $(SOUP) $(ROWS) $(ENGINES) $(SUBSHIPS) $(CORES) $(COMBINED)

$(TARGET): life_cycles.cpp decompose.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

$(SEARCH): life_search.cpp decompose.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

$(SHIPS): ship_search.cpp decompose.hpp
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $<

$(SOUP): soup_mine.cpp decompose.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

$(ROWS): row_search.cpp decompose.hpp
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $<

$(ENGINES): engine_search.cpp decompose.hpp
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $<

$(SUBSHIPS): find_subships.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $<

$(CORES): find_cores.cpp decompose.hpp
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $<

$(COMBINED): find_combinations.cpp decompose.hpp
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $<

test: $(TARGET) $(SEARCH) $(SHIPS) $(SOUP) $(ROWS) $(ENGINES) $(SUBSHIPS) $(CORES) $(COMBINED)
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
	./$(ROWS) --self-test
	# Known results: one 34-cell c/3 ship, one 44-cell 2c/5 ship, and only the glider in a 4-wide diagonal strip
	./$(ROWS) -p 3 -k 1 -w 15 --sym odd | grep ': 1 ships, COMPLETE'
	./$(ROWS) -p 5 -k 2 -w 15 --sym odd | grep ': 1 ships, COMPLETE'
	./$(ROWS) -p 4 -k 1 -w 4 --shear 1 --max-cells 20 | grep ': 1 ships, COMPLETE'
	# The glider in the two other strips for diagonal ships, and the two shortest c/2 ships in a sideways strip
	./$(ROWS) -p 4 -k 1 -w 5 --shear -1 --max-cells 20 | grep ': 1 ships, COMPLETE'
	./$(ROWS) -p 4 -k 1 -w 5 --drift 1 --max-cells 20 | grep ': 1 ships, COMPLETE'
	./$(ROWS) -p 4 -k 2 -w 7 --sideways --max-cells 17 | grep ': 2 ships, COMPLETE'
	# Both search methods must find the same ships, also if many ships share their front or back part
	./$(ROWS) -p 4 -k 2 -w 19 --sym odd --max-cells 50 | grep ': 7 ships, COMPLETE'
	./$(ROWS) -p 4 -k 2 -w 19 --sym odd --max-cells 50 --breadth-first | grep ': 7 ships, COMPLETE'
	./$(ROWS) -p 3 -k 1 -w 7 --sideways --max-cells 60 | grep ': 17 ships, COMPLETE'
	./$(ROWS) -p 3 -k 1 -w 7 --sideways --max-cells 60 --breadth-first | grep ': 17 ships, COMPLETE'
	./$(ROWS) -p 4 -k 2 -w 23 --sym gutter --max-cells 50 | grep ': 7 ships, COMPLETE'
	./$(ROWS) -p 4 -k 2 -w 23 --sym gutter --max-cells 50 --breadth-first --beam 5e6 | grep ': 7 ships, COMPLETE'
	./$(ROWS) -p 2 -k 1 -w 19 --sym glide --max-cells 60 | grep ': 126 ships, COMPLETE'
	./$(ROWS) -p 2 -k 1 -w 19 --sym glide --max-cells 60 --breadth-first | grep ': 126 ships, COMPLETE'
	# A front with a shorter period: a ship with period 12 behind a front with period 4, and the
	# heavy weight spaceship
	./$(ROWS) -p 12 -k 6 -w 11 --sym odd --max-cells 44 --front-period 4 | grep ': 2 ships, COMPLETE'
	# Diagonal rows: the glider, the smallest mirror symmetric c/4 ship, and the 4 narrowest glide symmetric ones
	./$(ROWS) -p 4 -k 1 -w 8 --diagonal none --max-cells 40 | grep ': 1 ships, COMPLETE'
	./$(ROWS) -p 4 -k 1 -w 15 --diagonal mirror --max-cells 100 | grep ': 1 ships, COMPLETE'
	./$(ROWS) -p 2 -k 1 -w 16 --diagonal glide --max-cells 200 | grep ': 4 ships, COMPLETE'
	./$(ENGINES) --self-test
	# A c/4 diagonal ship with two gliders inside
	printf '4 1 1 obo$$b2o$$bo!\n4 1 1 2ob2o2$$bo3bo$$bo2b4o$$bo6bobo2bo$$5bo7bo$$3b2o7bo$$6b2ob2o3bobo$$6bo2bo5b2o$$7b2o6bo2$$5b2o$$5b2o2$$7bobo$$8b2o$$8bo!\n' | ./$(SUBSHIPS) | grep -x '0 0'
	# A c/4 diagonal ship with one part that can be cut out
	echo '4 1 1 11bo3bo$$9bo4b2o$$14bo3bo$$9b4o3bobo$$9bo7b2o$$9bo$$7bobo$$4bo4bo$$2bo4b2o$$7bo3bo$$2b4o3bobo$$2bo7b2o$$2bo$$obo$$obo$$bo$$4bo$$2bobo$$3b2o!' | ./$(CORES) | grep -xF '4 1 1 4bo3bo$$2bo4b2o$$7bo3bo$$2b4o3bobo$$2bo7b2o$$2bo$$obo$$obo$$bo$$4bo$$2bobo$$3b2o!'
	# The first of these three c/3 ships can be made from the other two, so only two are kept
	printf '3 1 0 o$$b2o$$b2o$$o$$2bo$$b3o$$3bo$$3b2o$$bo$$2bo2bo$$6bo$$6b2o$$6bo$$4b3o$$5bo$$3bo$$4b2o$$4b2o$$3bo!\n3 1 0 o$$b2o$$b2o$$o$$2bo$$b3o$$3bo$$3b2o$$bo$$2bo2bo$$6bo$$6b2o$$5bobo$$7b2o2$$7bo$$5bobo$$5bobo$$6bo!\n3 1 0 2bo$$bobo$$3b2o$$bobo$$2b2o$$o$$bo2bo$$5bo$$5b2o$$5bo$$3b3o$$4bo$$2bo$$3b2o$$3b2o$$2bo!\n' | ./$(COMBINED) | wc -l | grep -x 2
	./$(TARGET) 3x3 --spaceships --summary
	./$(TARGET) 5x4 --spaceships --summary
	./$(TARGET) 5x4 --spaceships --up-to
	./$(TARGET) 5x5 --infinite --up-to
	./$(TARGET) 4x4 --infinite --static-only --summary
	./$(TARGET) 4x4 --infinite --cycles-only --summary
	./$(TARGET) 4x3 --infinite --no-prune --summary --verify

clean:
	rm -f $(TARGET) $(SEARCH) $(SHIPS) $(SOUP) $(ROWS) $(ENGINES) $(SUBSHIPS) $(CORES) $(COMBINED)
