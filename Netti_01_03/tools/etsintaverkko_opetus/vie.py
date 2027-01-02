#!/usr/bin/env python3
"""Opetettu etsintäverkko (npz) -> etsintaverkko.onnx, jonka ohjelma ajaa OpenCV:llä. Normalisointi sulautetaan painoihin. Käyttö: python vie.py keski.npz etsintaverkko.onnx (pieni verkko: pieni.npz kivitarkistus.onnx)"""
import sys
import numpy as np, onnx
from onnx import TensorProto as T, helper as H, numpy_helper as N
from opeta import LAAJ


def vie(q, ulos):
    solm, alku, x, n = [], [], "x", sum(k.endswith("/g") for k in q)
    def conv(i, w, b, s, d):
        nonlocal x
        alku.extend([N.from_array(np.ascontiguousarray(w.transpose(3, 2, 0, 1)).astype(np.float32), f"w{i}"), N.from_array(b.astype(np.float32), f"b{i}")]); k = w.shape[0]; solm.append(H.make_node("Conv", [x, f"w{i}", f"b{i}"], [f"c{i}"], kernel_shape=[k, k], strides=[s, s], dilations=[d, d], pads=[d * (k // 2)] * 4)); x = f"c{i}"
    for i in range(n):
        g = q[f"c{i}/g"] / np.sqrt(q[f"c{i}/v"] + 1e-3); conv(i, q[f"c{i}/w"] * g, q[f"c{i}/b"] - q[f"c{i}/m"] * g, 2 if i < 2 else 1, 1 if i < 2 else LAAJ[i - 2]); solm.append(H.make_node("Relu", [x], [f"r{i}"])); x = f"r{i}"
    conv(n, q["u/w"], q["u/b"], 1, 1)
    if int(q.get("jaa", 0)):                                 # jääkuvilla opetettu verkko: ohjelma tunnistaa sen ulostulon nimestä
        solm[-1].output[0] = x = "jaa"
    g = H.make_graph(solm, "etsintaverkko", [H.make_tensor_value_info("x", T.FLOAT, [1, q["c0/w"].shape[2], None, None])], [H.make_tensor_value_info(x, T.FLOAT, [1, q["u/b"].shape[0], None, None])], alku); m = H.make_model(g, opset_imports=[H.make_opsetid("", 13)]); m.ir_version = 8; onnx.checker.check_model(m); onnx.save(m, ulos)



def vie_pieni(q, ulos):
    """Pieni tarkistusverkko (opeta_pieni.py) -> onnx: 72 x 72 px ikkuna -> (kivi-logit, dx / 10, dy / 10)"""
    solm, alku, x, n = [], [], "x", sum(k.endswith("/g") for k in q)
    def conv(i, w, b, s, pad):
        nonlocal x
        alku.extend([N.from_array(np.ascontiguousarray(w.transpose(3, 2, 0, 1)).astype(np.float32), f"w{i}"), N.from_array(b.astype(np.float32), f"b{i}")]); solm.append(H.make_node("Conv", [x, f"w{i}", f"b{i}"], [f"c{i}"], kernel_shape=list(w.shape[:2]), strides=[s, s], pads=[pad] * 4)); x = f"c{i}"
    def relu(i):
        nonlocal x
        solm.append(H.make_node("Relu", [x], [f"r{i}"])); x = f"r{i}"
    for i in range(n):
        g = q[f"c{i}/g"] / np.sqrt(q[f"c{i}/v"] + 1e-3); conv(i, q[f"c{i}/w"] * g, q[f"c{i}/b"] - q[f"c{i}/m"] * g, 2 if i < 4 else 1, 1); relu(i)
    conv(n, q["d/w"], q["d/b"], 1, 0); relu(n); conv(n + 1, q["u/w"], q["u/b"], 1, 0)
    g = H.make_graph(solm, "kivitarkistus", [H.make_tensor_value_info("x", T.FLOAT, [None, 3, 72, 72])], [H.make_tensor_value_info(x, T.FLOAT, [None, 3, 1, 1])], alku); m = H.make_model(g, opset_imports=[H.make_opsetid("", 13)]); m.ir_version = 8; onnx.checker.check_model(m); onnx.save(m, ulos)


if __name__ == "__main__":
    q = dict(np.load(sys.argv[1])); (vie_pieni if "d/w" in q else vie)(q, sys.argv[2])
