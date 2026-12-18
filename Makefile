PY ?= .venv/bin/python

.PHONY: gates bench-kernel probe-hardware clean

# CPU gate suite. Must stay green and complete in under 10 minutes.
# The torch tests must not silently skip: the caller exports TMT_TORCH_SITE to
# the offline torch install and it is prepended to PYTHONPATH for pytest.
gates:
	@test -n "$$TMT_TORCH_SITE" || { echo "gates: TMT_TORCH_SITE is unset; export it to the offline torch site-packages directory" >&2; exit 2; }
	@PYTHONPATH="$$TMT_TORCH_SITE$${PYTHONPATH:+:$$PYTHONPATH}" $(PY) -c "import torch" || { echo "gates: torch is not importable from TMT_TORCH_SITE=$$TMT_TORCH_SITE" >&2; exit 2; }
	PYTHONPATH="$$TMT_TORCH_SITE$${PYTHONPATH:+:$$PYTHONPATH}" TMT_TORCH_SITE="$$TMT_TORCH_SITE" $(PY) -m pytest -q

# SM75 kernel microbenchmark (CPU proxy always runs; T4 command printed).
bench-kernel:
	$(PY) tools/bench_kernel.py

# Hardware probe (MX150/T4 variant) + embedder lock.
probe-hardware:
	$(PY) tools/probe_hardware.py

clean:
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
