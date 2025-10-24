/*
Name: Henry Poulin
Class: ECE 4122
Last Date Modified: 10/6/23

Description:
Single file driver for Lab 2: Conway's Game of Life
Parses command-line flags with defaults: n=8, c=5, x=800, y=600, t=THRD
Derives grid size from window/cell sizes: W = x/c, H = y/c
Initializes the grid randomly and evolves generations with toroidal-wrapping neighbors
Implements three stepping modes: sequential, std::thread, and OpenMP
Measures only the compute step, prints rolling 100 generation time in microseconds with the required wording
*/

#include <SFML/Graphics.hpp>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>
#include <omp.h>

// Types and Args

enum class Mode { SEQ, THRD, OMP };

struct Args {
	int n = 8; // worker threads
	int c = 5; // cell size
	int x = 800; // window width
	int y = 600; // window height
	Mode t = Mode::THRD;
};

/*
Case-sensitive C-string equality helper
Inputs: a, b - null-terminated C-strings
Returns: true if strings are identical, false otherwise
*/
static inline bool ieq(const char* a, const char* b) {
	return std::strcmp(a, b) == 0;
}

/*
Parse command-line arguments for -n, -c, -x, -y, -t
Inputs: argc, argv from main()
Outputs: writes warnings to stderr for unknown/partial args or invalid modes
Returns: Args struct populated with parsed or default values
*/
static Args parse_args(int argc, char** argv) {
	Args a;
	for (int i = 1; i < argc; ++i)
	{
		if (ieq(argv[i], "-n") && i + 1 < argc)
		{
			a.n = std::atoi(argv[++i]);
			// Clamp to at least 2
			if (a.n < 2)
			{
				a.n = 2;
			}
		}
		else if (ieq(argv[i], "-c") && i + 1 < argc)
		{
			a.c = std::max(1, std::atoi(argv[++i]));
		}
		else if (ieq(argv[i], "-x") && i + 1 < argc)
		{
			a.x = std::max(1, std::atoi(argv[++i]));
		}
		else if (ieq(argv[i], "-y") && i + 1 < argc)
		{
			a.y = std::max(1, std::atoi(argv[++i]));
		}
		else if (ieq(argv[i], "-t") && i + 1 < argc)
		{
			std::string m = argv[++i];
			if (m == "SEQ")
			{
				a.t = Mode::SEQ;
			}
			else if (m == "THRD")
			{
				a.t = Mode::THRD;
			}
			else if (m == "OMP")
			{
				a.t = Mode::OMP;
			}
			else
			{
				std::cerr << "Unknown mode '" << m << "', using THRD.\n";
				a.t = Mode::THRD;
			}
		}
		else
		{
			std::cerr << "Ignoring unknown/partial arg: " << argv[i] << "\n";
		}
	}
	return a;
}

/*
Wrap an integer index into [0, n)
Inputs: i - possibly negative or >= n; n - positive bound
Returns: Value r in [0, n) equivalent to i modulo n
*/
static inline int wrap(int i, int n) {
	int r = i % n;
	return (r < 0) ? r + n : r;
}

// Life Model

/*
Represent the Game of Life grid and implement update steps
Encoding +1 = alive, otherwise dead
Members: W, H: grid width/height; curr/next: double buffers of +1 or -1 cells
*/
struct Life {
	int W, H;
	std::vector<int8_t> curr, next;

	/*
	Construct grid buffers of size W*H initialized to -1 (dead)
	Inputs: W_, H_ - desired grid dimensions
	Outputs: Allocates curr and next vectors
	*/
	Life(int W_, int H_) : W(W_), H(H_), curr(W_*H_, -1), next(W_*H_, -1) {}

	/*
	Convert (row, col) to linear index for 1D vector storage
	Inputs: r - row in [0, H); c - col in [0, W)
	Returns: Linear index r*W + c
	*/
	inline int idx(int r, int c) const { return r * W + c; }

	/*
	Count the 8 neighbors of cell (r, c) using toroidal wrap
	Inputs: r, c - cell coordinates
	Returns: Unsigned 8-bit neighbor count in [0, 8]
	*/
	inline uint8_t neighborsToroid(int r, int c) const
	{
		int sum = 0;
		// Loop over the 8 neighbors
		for (int dr = -1; dr <= 1; ++dr)
		{
			for (int dc = -1; dc <= 1; ++dc)
			{
				if (dr || dc)
				{
					// Wrap rows/cols to implement an "infinite" torus
					sum += curr[idx(wrap(r + dr, H), wrap(c + dc, W))];
				}
			}
		}
		// Convert sum to alive count
		return uint8_t((sum + 8) / 2);
	}

	/*
	Advance one generation sequentially
	Outputs: Writes next-state grid into 'next' and swaps with 'curr'
	*/

	void stepSeq()
	{
		// Traverse every cell; compute neighbor count and apply rules
		for (int r = 0; r < H; ++r)
		{
			for (int c = 0; c < W; ++c)
			{
				uint8_t n = neighborsToroid(r, c);
				int8_t alive = curr[idx(r, c)];
				// Rules: survive with 2 or 3; birth with exactly 3
				next[idx(r, c)] = ((alive > 0 && (n == 2 || n == 3)) || (alive < 0 && n == 3)) ? int8_t(+1) : int8_t(-1);
			}
		}
		// Swap buffers to make 'next' the current generation
		curr.swap(next);
	}

	/*
	Advance one generation using std::thread row-block partitioning
	Inputs: nthreads - desired worker threads
	Outputs: Writes next-state grid; swaps with curr at end
	*/
	void stepThreads(int nthreads)
	{
		// Ensure at least two threads and not more than H
		nthreads = std::max(2, std::min(nthreads, H));

		std::vector<std::thread> ts;
		ts.reserve(nthreads);

		// Worker updates a contiguous row range [r0, r1)
		auto worker = [&](int r0, int r1) {
			for (int r = r0; r < r1; ++r)
			{
				// Inner loop over columns to compute next [r, *]
				for (int c = 0; c < W; ++c)
				{
					uint8_t n = neighborsToroid(r, c);
					int8_t alive = curr[idx(r, c)];
					next[idx(r, c)] = ((alive > 0 && (n == 2 || n == 3)) || (alive < 0 && n == 3)) ? int8_t(+1) : int8_t(-1);
				}
			}
		};

		// Evenly split rows across threads
		int base = H / nthreads, rem = H % nthreads, start = 0;
		for (int t = 0; t < nthreads; ++t)
		{
			int rows = base + (t < rem ? 1 : 0);
			int r0 = start, r1 = r0 + rows;
			start = r1;
			ts.emplace_back(worker, r0, r1);
		}

		// Join all workers before swapping buffers
		for (auto& th : ts)
		{
			th.join();
		}
		curr.swap(next);
	}

	/*
	Advance one generation using OpenMP
	Inputs: nthreads - desired OMP threads; ignored if no OpenMP
	Outputs: Writes next-state grid; swaps with curr at end
	*/
	void stepOmp(int nthreads)
	{
		if (nthreads < 2)
		{
			nthreads = 2;
		}
		omp_set_num_threads(nthreads);

		// Parallelize outer loop; static schedule partitions rows evenly
		#pragma omp parallel for schedule(static)
		for (int r = 0; r < H; ++r) 
		{
			for (int c = 0; c < W; ++c)
			{
				uint8_t n = neighborsToroid(r, c);
				int8_t alive = curr[idx(r, c)];
				next[idx(r, c)] = ((alive > 0 && (n == 2 || n == 3)) || (alive < 0 && n == 3)) ? int8_t(+1) : int8_t(-1);
			}
		}
		curr.swap(next);
	}
};

// main

/*
Program entry point: parse flags, allocate grids, seed RNG, and run the simulation loop
Measures and prints rolling 100-generation times
Inputs: ardc, argv - command-line arguments
Outputs: Writes timing lines to stdout and warnings to stderr
Returns: int - standard process exit code (never reached)
*/
int main(int argc, char** argv) {
	Args a = parse_args(argc, argv);

	// Derive grid size from window dimensions and cell size
	// Ensure at least 1x1 grid to avoid degenerate dimensions
	int W = std::max(1, a.x / a.c);
	int H = std::max(1, a.y / a.c);

	Life life(W, H);

	// Random initialization
	std::mt19937 rng(12345);
	std::uniform_int_distribution<int> bit01(0, 1);
	for (auto& v : life.curr)
	{
		v = static_cast<int8_t>(bit01(rng) ? +1 : -1);
	}

	using clock = std::chrono::high_resolution_clock;
	std::vector<long long> ring;
	ring.reserve(100); // store last 100 generation times in microseconds

	// If mode is SEQ, -n is ignored; otherwise enforce n >= 2
	if (a.t != Mode::SEQ && a.n < 2)
	{
		a.n = 2;
	}

	// Graphics Setup
	// Create an SFML window sized by -x and -y arguments
	sf::RenderWindow window(sf::VideoMode(a.x, a.y), "Conway's Game of Life");

	// Pre-allocate a rectangle shape the size of a cell
	sf::RectangleShape cellShape(sf::Vector2f(float(a.c), float(a.c)));
	cellShape.setFillColor(sf::Color::White);

	// Main loop
	while (window.isOpen())
	{
		// Handle input/events
		sf::Event e;
		while (window.pollEvent(e))
		{
			if (e.type == sf::Event::Closed)
			{
				window.close();
			}
			else if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Escape)
			{
				window.close();
			}
		}

		// Compute next generation (time ONLY this block)
		auto t0 = clock::now();

		// Dispatch to the selected stepping mode
		switch (a.t) {
			case Mode::SEQ:
				life.stepSeq();
				break;
			case Mode::THRD:
				life.stepThreads(a.n);
				break;
			case Mode::OMP:
				life.stepOmp(a.n);
				break;
		}

		// Stop timer immediately after compute step
		auto t1 = clock::now();
		long long us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
		ring.push_back(us);

		// Once we have 100 generation times, print the rolling total and clear
		if (static_cast<int>(ring.size()) == 100)
		{
			long long total = 0;
			// Sum the last 100 microseconds timings
			for (auto v : ring)
			{
				total += v;
			}

			// Print exactly as the handout specifies for each mode
			if (a.t == Mode::SEQ)
			{
				std::cout << "100 generations took " << total << " microseconds with single thread.\n";
			}
			else if (a.t == Mode::THRD)
			{
				std::cout << "100 generations took " << total << " microseconds with " << a.n << " std::threads.\n";
			}
			else // Mode::OMP
			{
				std::cout << "100 generations took " << total << " microseconds with " << a.n << " OMP threads.\n";
			}
			ring.clear();
			std::cout.flush(); // ensure timely display when piping output
		}

		// Render current grid
		window.clear(sf::Color::Black);

		// Draw only alive cells as white squares at (c * a.c, r * a.c)
		for (int r = 0; r < H; ++r)
		{
			// Compute row's y position once for small savings
			float ypix = static_cast<float>(r * a.c);
			int base = r * W;
			for (int c = 0; c < W; ++c)
			{
				if (life.curr[base + c] > 0) // +1 alive; -1 dead
				{
					cellShape.setPosition(static_cast<float>(c * a.c), ypix);
					window.draw(cellShape);
				}
			}
		}

		 window.display();
	}

	return 0;
}