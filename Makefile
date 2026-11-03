PYTHON ?= python

.PHONY: help install test run visualize clean

help:
	@echo "make install    安装开发依赖"
	@echo "make test       跑全部测试"
	@echo "make run        跑全流程并落盘到 out/"
	@echo "make visualize  生成 out/visualize.html"
	@echo "make clean      删除 out/ 与测试缓存"

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

test:
	$(PYTHON) -m pytest -q

run:
	$(PYTHON) main.py run --out out

visualize:
	$(PYTHON) main.py visualize

clean:
	rm -rf out .pytest_cache
