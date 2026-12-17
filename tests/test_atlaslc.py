import shutil
import subprocess

import numpy as np
import pytest

from atlaslc import (
    EMPTY,
    AtlasConfig,
    BudgetConfig,
    CodecConfig,
    GaussianAsset,
    OrderingConfig,
    adaptive_keep_ratio,
    build_atlas_map,
    build_shared_ordering,
    compress,
    decompress,
    deterministic_pack,
    largest_remainder_quotas,
    local_competition_prune,
    morton_codes,
    read_ply,
    write_ply,
)
from atlaslc.codec import copy_fill_index, dequantize, quantize, to_codec_domain
from atlaslc.container import decode_occupancy, encode_occupancy
from atlaslc.ordering import choose_seam, conditional_rank_transform, weighted_midrank, weighted_rank_transform
from atlaslc.pruning import competition_cells


def make_asset(n=4000, degree=3, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    means = d * (1 + 0.05 * rng.normal(size=(n, 1))) * [1.0, 0.6, 1.4]
    return GaussianAsset(
        means=means,
        opacities=rng.normal(size=n) * 2,
        scales=rng.normal(size=(n, 3)) - 4,
        rotations=rng.normal(size=(n, 4)),
        sh_dc=rng.normal(size=(n, 3)),
        sh_rest=0.1 * rng.normal(size=(n, (degree + 1) ** 2 - 1, 3)),
    )


def hevc_available():
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "libx265" in out


def test_weighted_midrank_matches_definition():
    np.testing.assert_allclose(weighted_midrank(np.array([1.0, 3.0, 4.0])), [1 / 16, 5 / 16, 6 / 8])
    np.testing.assert_allclose(weighted_midrank(np.ones(4)), [0.125, 0.375, 0.625, 0.875])


def test_conditional_rank_is_a_cdf_inside_each_group():
    rng = np.random.default_rng(1)
    x = rng.random(1000)
    w = rng.random(1000) + 0.1
    g = rng.integers(0, 7, 1000)
    v = conditional_rank_transform(x, w, g)
    for group in range(7):
        rows = g == group
        order = np.argsort(x[rows], kind="stable")
        np.testing.assert_allclose(v[rows][order], weighted_midrank(w[rows][order]))


def test_seam_avoids_weighted_mass():
    u0 = np.concatenate([np.full(100, 0.01), np.linspace(0.2, 0.8, 500)])
    seam = choose_seam(u0, np.ones(len(u0)), bins=256, window=2)
    assert 0.8 < seam or seam < 0.2
    assert not (abs(seam - 0.01) < 2 / 256)


def test_shared_ordering_is_uniform_in_weighted_mass():
    asset = make_asset(20000)
    opacity = asset.opacity()
    ordering = build_shared_ordering(asset.means, opacity, OrderingConfig())
    assert (ordering.u > 0).all() and (ordering.u < 1).all()
    assert (ordering.v > 0).all() and (ordering.v < 1).all()
    w = ordering.weights
    hist = np.bincount(np.minimum((ordering.u * 16).astype(int), 15), weights=w, minlength=16)
    np.testing.assert_allclose(hist / w.sum(), 1 / 16, atol=0.01)


def test_budget_formula():
    b = BudgetConfig(m0=50_000, rho_min=0.1, rho_max=1.0, beta=1.0)
    assert adaptive_keep_ratio(25_000, 262_144, b) == 1.0
    assert adaptive_keep_ratio(100_000, 262_144, b) == 0.5
    assert adaptive_keep_ratio(1_000_000, 262_144, b) == 0.1
    assert adaptive_keep_ratio(5_000_000, 262_144, b) == pytest.approx(262_144 / 5_000_000)


@pytest.mark.parametrize("target", [3, 40, 333, 950])
def test_largest_remainder_quotas(target):
    rng = np.random.default_rng(target)
    counts = rng.integers(0, 60, 64)
    counts[::9] = 0
    rho = target / counts.sum()
    q = largest_remainder_quotas(counts, rho, target)
    assert q.sum() == target
    assert (q >= 0).all() and (q <= counts).all()
    assert np.abs(q - rho * counts).max() < 1.0


def test_largest_remainder_uses_current_residuals():
    np.testing.assert_array_equal(largest_remainder_quotas(np.array([9, 24, 24, 24, 24]), 0.1, 11), [1, 3, 3, 2, 2])


def _cells_fixture(counts):
    u = np.concatenate([np.full(n, (c + 0.5) / len(counts)) for c, n in enumerate(counts)])
    return u, np.full(len(u), 0.5)


def test_coverage_floor_then_global_trim_by_score():
    u, v = _cells_fixture([100, 1, 1, 1])
    scores = np.concatenate([np.linspace(1.0, 0.5, 100), [0.01, 0.02, 0.03]])
    grid = (4, 1)
    result = local_competition_prune(u, v, scores, 1000, grid, keep_ratio=4 / 103)
    assert result.coverage_enforced and result.reconciled == 3
    np.testing.assert_array_equal(result.keep, [0, 100, 101, 102])
    result = local_competition_prune(u, v, scores, 1000, grid, keep_ratio=3 / 103)
    assert not result.coverage_enforced
    np.testing.assert_array_equal(result.keep, [0, 1, 2])


def test_ties_share_their_midrank():
    x = np.array([0.5, 0.5, 0.2])
    np.testing.assert_allclose(weighted_rank_transform(x, np.ones(3)), [2 / 3, 2 / 3, 1 / 6])
    rng = np.random.default_rng(2)
    x = rng.integers(0, 20, 500) / 20.0
    w = rng.random(500)
    perm = rng.permutation(500)
    np.testing.assert_allclose(weighted_rank_transform(x, w)[perm], weighted_rank_transform(x[perm], w[perm]))


def test_local_competition_keeps_top_opacity_inside_each_cell():
    asset = make_asset(20000)
    opacity = asset.opacity()
    ordering = build_shared_ordering(asset.means, opacity)
    result = local_competition_prune(ordering.u, ordering.v, opacity, 262_144, (64, 64), BudgetConfig(m0=8000))
    assert len(result.keep) == result.target == 8000
    keep = np.zeros(len(opacity), bool)
    keep[result.keep] = True
    cells = competition_cells(ordering.u, ordering.v, (64, 64))
    for cell in np.unique(cells)[:200]:
        rows = cells == cell
        if keep[rows].any() and (~keep[rows]).any():
            assert opacity[rows & keep].min() >= opacity[rows & ~keep].max()
    assert result.covered_cells == result.occupied_cells


def test_survivors_never_exceed_capacity():
    asset = make_asset(5000)
    atlas = build_atlas_map(asset.means, asset.opacity(), AtlasConfig(height=32, width=32, packing_grid=(4, 4),
                                                                       competition_grid=(8, 8)))
    assert len(atlas.pruning.keep) <= 32 * 32


def test_morton_codes_order_octants():
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float)
    codes = morton_codes(pts)
    assert codes[0] < codes[1] < codes[2] < codes[3] < codes[4]


def test_packing_is_collision_free_with_overflow():
    rng = np.random.default_rng(0)
    n = 3000
    u = np.concatenate([rng.random(n - 500) * 0.2, rng.random(500)])
    v = rng.random(n)
    means = rng.normal(size=(n, 3))
    kept = np.arange(n)
    result = deterministic_pack(u, v, means, kept, 64, 64, 1, (8, 8))
    flat = result.index_map.reshape(-1)
    assert sorted(flat[flat != EMPTY].tolist()) == kept.tolist()
    assert result.overflow > 0 and result.overfull_bins > 0
    assert np.array_equal(flat[result.slots], kept)


def test_packing_places_points_in_their_bin_in_morton_raster_order():
    rng = np.random.default_rng(3)
    n = 500
    u, v = rng.random(n), rng.random(n)
    means = rng.normal(size=(n, 3))
    result = deterministic_pack(u, v, means, np.arange(n), 64, 64, 2, (4, 4))
    assert result.overflow == 0
    index_map = result.index_map
    codes = morton_codes(means)
    for by in range(4):
        for bx in range(4):
            block = index_map[by * 16:(by + 1) * 16, bx * 16:(bx + 1) * 16].reshape(-1)
            members = block[block != EMPTY]
            assert (block[: len(members)] != EMPTY).all()
            assert np.all(np.diff(codes[members].astype(np.float64)) >= 0)
            assert np.all(np.minimum((u[members] * 4).astype(int), 3) == bx)
            assert np.all(np.minimum((v[members] * 4).astype(int), 3) == by)


def test_atlas_map_is_deterministic_and_permutation_invariant():
    asset = make_asset(6000)
    config = AtlasConfig(budget=BudgetConfig(m0=3000))
    a = build_atlas_map(asset.means, asset.opacity(), config)
    b = build_atlas_map(asset.means, asset.opacity(), config)
    np.testing.assert_array_equal(a.index_map, b.index_map)
    perm = np.random.default_rng(1).permutation(asset.count)
    c = build_atlas_map(asset.means[perm], asset.opacity()[perm], config)
    np.testing.assert_array_equal(np.sort(perm[c.pruning.keep]), a.pruning.keep)
    flat_a = a.index_map.reshape(-1)
    flat_c = c.index_map.reshape(-1)
    np.testing.assert_array_equal(flat_a >= 0, flat_c >= 0)
    np.testing.assert_array_equal(flat_a[flat_a >= 0], perm[flat_c[flat_c >= 0]])


def test_ply_roundtrip(tmp_path):
    asset = make_asset(100, degree=2)
    write_ply(tmp_path / "a.ply", asset)
    back = read_ply(tmp_path / "a.ply")
    for name in ("means", "opacities", "scales", "rotations", "sh_dc", "sh_rest"):
        np.testing.assert_array_equal(getattr(back, name), getattr(asset, name))


def test_quantization_error_bound():
    values = np.random.default_rng(0).normal(size=(1000, 5))
    codes, lo, hi = quantize(values, 12)
    error = np.abs(dequantize(codes, lo, hi, 12) - values)
    assert (error <= (hi - lo) / 4095 / 2 + 1e-6).all()


def test_copy_fill_index_points_to_occupied_pixels():
    mask = np.zeros((8, 8), bool)
    mask[2, 3] = mask[5, 3] = mask[0, 6] = True
    src = copy_fill_index(mask)
    assert mask.reshape(-1)[src].all()
    assert src[7 * 8 + 3] == 5 * 8 + 3 and src[0 * 8 + 3] == 2 * 8 + 3


def test_occupancy_encodings_roundtrip():
    asset = make_asset(3000)
    atlas = build_atlas_map(asset.means, asset.opacity(), AtlasConfig(height=64, width=64, packing_grid=(8, 8),
                                                                       competition_grid=(16, 16)))
    occupancy = atlas.index_map >= 0
    kind, data = encode_occupancy(occupancy, (8, 8))
    assert kind == "block_prefix"
    header = {"height": 64, "width": 64, "slots": 1, "packing_grid": [8, 8]}
    np.testing.assert_array_equal(decode_occupancy(kind, data, header), occupancy)
    random = np.random.default_rng(0).random((64, 64, 1)) < 0.3
    kind, data = encode_occupancy(random, (8, 8))
    assert kind == "bitmask"
    np.testing.assert_array_equal(decode_occupancy(kind, data, header), random)


def _reference(asset, result):
    flat = result.atlas.index_map.reshape(-1)
    return to_codec_domain(asset, flat[flat >= 0])


@pytest.mark.parametrize("degree", [0, 3])
@pytest.mark.parametrize("slots", [1, 2])
def test_zlib_roundtrip_is_exact_up_to_quantization(degree, slots):
    asset = make_asset(3000, degree)
    config = AtlasConfig(height=64, width=64, slots_per_pixel=slots, packing_grid=(8, 8), competition_grid=(16, 16),
                         budget=BudgetConfig(m0=2000))
    result = compress(asset, config, CodecConfig(codec="zlib", bit_depth=12))
    decoded, report = decompress(result.payload)
    assert decoded.count == report["count"] == 2000 and decoded.sh_degree == degree
    ref = _reference(asset, result)
    got = to_codec_domain(decoded)
    bound = (ref.max(0) - ref.min(0)) / 4095 / 2 + 1e-5
    bound[[9, 10, 11, -2]] *= 4
    assert (np.abs(got - ref) <= bound).all()


@pytest.mark.skipif(not hevc_available(), reason="FFmpeg with libx265 not available")
@pytest.mark.parametrize("chroma,bits", [("444", 12), ("420", 10), ("444", 8)])
def test_hevc_lossless_roundtrip(chroma, bits):
    asset = make_asset(3000)
    config = AtlasConfig(height=64, width=64, packing_grid=(8, 8), competition_grid=(16, 16))
    lossless = compress(asset, config, CodecConfig(lossless=True, chroma=chroma, bit_depth=bits))
    raw = compress(asset, config, CodecConfig(codec="zlib", chroma=chroma, bit_depth=bits))
    a, _ = decompress(lossless.payload)
    b, _ = decompress(raw.payload)
    for name in ("means", "opacities", "scales", "rotations", "sh_dc", "sh_rest"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


@pytest.mark.skipif(not hevc_available(), reason="FFmpeg with libx265 not available")
def test_hevc_lossy_payload_shrinks_with_qp():
    asset = make_asset(4000)
    config = AtlasConfig(height=64, width=64, packing_grid=(8, 8), competition_grid=(16, 16))
    sizes = [len(compress(asset, config, CodecConfig(qp=qp)).payload) for qp in (1, 12, 20)]
    assert sizes[0] > sizes[1] > sizes[2]
    decoded, _ = decompress(compress(asset, config, CodecConfig(qp=1)).payload)
    assert decoded.count == 4000


@pytest.mark.parametrize("slots", [1, 2])
def test_direct_pack_is_collision_free(slots):
    from atlaslc import direct_pack

    rng = np.random.default_rng(5)
    n = 900
    u = np.concatenate([np.full(300, 0.999), rng.random(n - 300)])
    v = np.concatenate([np.full(300, 0.999), rng.random(n - 300)])
    result = direct_pack(u, v, np.arange(n), 32, 32, slots)
    flat = result.index_map.reshape(-1)
    assert sorted(flat[flat != EMPTY].tolist()) == list(range(n))
    assert np.array_equal(flat[result.slots], np.arange(n))
