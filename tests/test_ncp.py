"""Normal-centred prototypes: transforms, product assignment, and arm relationships."""

from __future__ import annotations

import pytest
import torch

from fscl.fewshot import ncp


def _ref(seed: int = 0, d: int = 8):
    g = torch.Generator().manual_seed(seed)
    mean_a, mean_b = torch.randn(d, generator=g) * 3, torch.randn(d, generator=g) * 3
    na = mean_a + torch.randn(50, d, generator=g) * torch.linspace(0.1, 2.0, d)
    nb = mean_b + torch.randn(50, d, generator=g) * 0.5
    emb = torch.cat([na, nb])
    return ncp.NormalReference.from_embeddings(("a",) * 50 + ("b",) * 50, emb), na, nb


def test_reference_statistics_and_assignment():
    ref, na, nb = _ref()
    assert ref.products == ("a", "b")
    torch.testing.assert_close(ref.mean[0], na.mean(0))
    torch.testing.assert_close(ref.var[1], nb.var(0))
    assert (ref.assign(na) == 0).all() and (ref.assign(nb) == 1).all()


def test_center_subtracts_the_assigned_products_normal_mean():
    ref, na, nb = _ref()
    x = torch.cat([na[:3], nb[:3]])
    z = ncp.transform("ncp_center", x, ref)
    torch.testing.assert_close(z[:3], na[:3] - ref.mean[0])
    torch.testing.assert_close(z[3:], nb[:3] - ref.mean[1])


def test_shrinkage_endpoints():
    ref, _, _ = _ref()
    full = ref.scale(1.0)  # isotropic: every dimension divided by the same number
    assert torch.allclose(full, full[:, :1].expand_as(full))
    torch.testing.assert_close(ref.scale(0.0) ** 2, ref.var + ncp.EPS)


def test_full_ncp_with_isotropic_weighting_ranks_like_centring():
    """lam = 1 divides each product's features by one scalar; within one product (the
    within-product benchmark) cosine prototypes are scale-invariant, so predictions match."""
    ref, na, _ = _ref()
    g = torch.Generator().manual_seed(1)
    s = na[:10] + torch.randn(10, 8, generator=g)
    q = na[10:30] + torch.randn(20, 8, generator=g)
    sy = torch.arange(5).repeat_interleave(2)
    zc_s, zc_q = ncp.transform("ncp_center", s, ref), ncp.transform("ncp_center", q, ref)
    zf_s, zf_q = (ncp.transform("ncp", x, ref, lam=1.0) for x in (s, q))
    assert torch.equal(ncp.predict(zc_s, sy, zc_q, 5), ncp.predict(zf_s, sy, zf_q, 5))


def test_simpleshot_needs_base_mean_and_unknown_arm_rejected():
    ref, na, _ = _ref()
    with pytest.raises(ValueError, match="base-class mean"):
        ncp.transform("simpleshot", na, ref)
    torch.testing.assert_close(
        ncp.transform("simpleshot", na, ref, base_mean=na.mean(0)), na - na.mean(0)
    )
    with pytest.raises(ValueError, match="unknown NCP arm"):
        ncp.transform("ncp_typo", na, ref)


def test_global_centre_is_the_mean_of_product_means():
    ref, na, _ = _ref()
    torch.testing.assert_close(ncp.transform("ncp_global", na, ref), na - ref.mean.mean(0))


def test_protonet_arm_is_identity():
    ref, na, _ = _ref()
    assert ncp.transform("protonet_frozen", na, ref) is na
