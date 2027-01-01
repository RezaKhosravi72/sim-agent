// Transfer-matrix code for flat layers at normal incidence. It shares no line with the FDTD code.
// Usage: transfer_matrix input.txt output.txt      (file format: see interface.py)
//
// Each layer of index n and thickness d has the matrix
//     | cos(a)          -i sin(a) / n |
//     | -i n sin(a)      cos(a)       |        a = 2 pi n d / wavelength
// The product of all layer matrices connects the field on the left with the field on the right.
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using C = std::complex<double>;
struct Layer { double d, n; };

int fail(const std::string& why) { std::cerr << "transfer_matrix: " << why << "\n"; return 1; }

int main(int argc, char** argv) {
    if (argc != 3) return fail("usage: transfer_matrix input.txt output.txt");
    std::ifstream in(argv[1]);
    std::string line, key;
    if (!std::getline(in, line) || line != "layered-stack 1") return fail("the input does not start with 'layered-stack 1'");

    std::vector<double> waves;
    std::vector<Layer> layers;
    double nl = 1.0, nr = 1.0;
    bool complete = false;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        if (!(s >> key)) continue;
        if (key == "end") { complete = true; break; }
        if (key == "wavelength_nm") { double w; while (s >> w) waves.push_back(w); }
        else if (key == "n_left") s >> nl;
        else if (key == "n_right") s >> nr;
        else if (key == "layer") { Layer l; if (!(s >> l.d >> l.n)) return fail("a layer needs a thickness and an index"); layers.push_back(l); }
        else return fail("unknown key '" + key + "'");
    }
    if (!complete) return fail("the input is incomplete: 'end' is missing");

    std::ofstream out(argv[2]);
    out << std::setprecision(17) << "stack-result 1\n";
    const double pi = std::acos(-1.0);
    for (double w : waves) {
        C a = 1, b = 0, c = 0, d = 1;                       // product of the layer matrices, starts as the unit matrix
        for (const Layer& l : layers) {
            const double phase = 2 * pi * l.n * l.d / w;
            const C co = std::cos(phase), si = C(0, -std::sin(phase));
            const C a2 = a * co + b * si * l.n, b2 = a * si / l.n + b * co;
            const C c2 = c * co + d * si * l.n, d2 = c * si / l.n + d * co;
            a = a2; b = b2; c = c2; d = d2;
        }
        const C e = a + b * nr, h = c + d * nr;             // electric and magnetic field on the left, for field 1 on the right
        const C r = (nl * e - h) / (nl * e + h), t = 2 * nl / (nl * e + h);
        out << w << " " << std::norm(r) << " " << nr / nl * std::norm(t) << "\n";
    }
    out << "end\n";
    return out ? 0 : fail("cannot write the output");
}
