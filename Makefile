PY ?= .venv/bin/python

.PHONY: gates bench-kernel probe-hardware clean

# CPU gate suite. Must stay green and complete in under 10 minutes.
gates:
	$(PY) -m pytest -q

# SM75 kernel microbenchmark (CPU proxy always runs; T4 command printed).
bench-kernel:
	$(PY) tools/bench_kernel.py

# Hardware probe (MX150/T4 variant) + embedder lock.
probe-hardware:
	$(PY) tools/probe_hardware.py

clean:
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
