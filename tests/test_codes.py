"""The two codes against formulas and against each other, and the files between them."""
import numpy as np
import pytest

from evals.make_tasks import film, interface, mirror
from sim_agent.codes import run_fdtd, run_transfer_matrix
from sim_agent.interface import InputError, Result, Stack, read_result, read_stack, write_result, write_stack

PAIR = ((600 / 4 / 2.4, 2.4), (600 / 4 / 1.46, 1.46))
CASES = [
    (Stack((600.0,), n_right=1.5), interface(1, 1.5)),
    (Stack((600.0,), ((100.0, 1.5),)), film(100, 1.5, 600)),
    (Stack((800.0,), ((99.6, 1.38),), n_right=1.52), film(99.6, 1.38, 800, 1, 1.52)),
    (Stack((600.0,), PAIR * 5, n_right=1.5), mirror(5, 2.4, 1.46, 600, 600, 1.5)),
    (Stack((750.0,), PAIR * 5, n_right=1.5), mirror(5, 2.4, 1.46, 600, 750, 1.5)),
]


@pytest.mark.parametrize("stack, expected", CASES)
def test_codes_agree_with_the_formula(stack, expected):
    exact, fdtd = run_transfer_matrix(stack), run_fdtd(stack)
    assert (exact.R[0], exact.T[0]) == pytest.approx((expected, 1 - expected), abs=1e-9)
    assert (fdtd.R[0], fdtd.T[0]) == pytest.approx((expected, 1 - expected), abs=2e-3)


def test_several_wavelengths_in_one_run():
    waves = (500.0, 550.0, 600.0, 650.0)
    expected = [film(310, 2.0, w) for w in waves]
    stack = Stack(waves, ((310.0, 2.0),))
    assert run_transfer_matrix(stack).R == pytest.approx(expected, abs=1e-9)
    assert run_fdtd(stack).R == pytest.approx(expected, abs=2e-3)


def test_power_is_conserved():
    for code in (run_fdtd, run_transfer_matrix):
        r = code(Stack((500.0, 600.0, 700.0), ((310.0, 2.0),)))
        assert np.allclose(np.add(r.R, r.T), 1, atol=1e-3)


def test_fdtd_error_falls_with_the_square_of_the_cell_size():
    # 128 nm is a whole number of cells on all three grids, so only the error of the method remains
    stack = Stack((600.0,), ((128.0, 1.5),))
    exact = film(128, 1.5, 600)
    cell = [600 / 1.5 / c for c in (25, 50, 100)]  # nm: 16, 8, 4
    errors = [abs(run_fdtd(stack, cells=c).R[0] - exact) for c in (25, 50, 100)]
    order = np.polyfit(np.log(cell), np.log(errors), 1)[0]
    assert order == pytest.approx(2, abs=0.2)


def test_files_keep_every_digit(tmp_path):
    s = Stack((600.1, 1 / 3), ((0.1, 1.5), (200.0, 2.25)), n_right=1.52)
    write_stack(tmp_path / "s.txt", s)
    assert read_stack(tmp_path / "s.txt") == s
    r = Result((600.1,), (0.1 + 0.2,), (0.7,))
    write_result(tmp_path / "r.txt", r)
    assert read_result(tmp_path / "r.txt") == r


def test_a_cut_off_file_is_noticed(tmp_path):
    f = tmp_path / "s.txt"
    write_stack(f, CASES[1][0])
    f.write_text(f.read_text().replace("end\n", ""))
    with pytest.raises(InputError, match="incomplete"):
        read_stack(f)


@pytest.mark.parametrize("bad, words", [
    (dict(wavelengths_nm=(600,), layers=((-200, 1.5),)), "thickness_nm must be > 0"),
    (dict(wavelengths_nm=(0,)), "wavelength_nm must be > 0"),
    (dict(wavelengths_nm=(600,), layers=((200, 0.5),)), "refractive_index must lie between"),
])
def test_wrong_input_gives_a_helpful_message(bad, words):
    with pytest.raises(InputError, match=words):
        Stack(**bad)


def test_fdtd_says_what_it_cannot_do():
    with pytest.raises(InputError, match="transfer-matrix"):
        run_fdtd(Stack((600.0,), n_left=1.5))
