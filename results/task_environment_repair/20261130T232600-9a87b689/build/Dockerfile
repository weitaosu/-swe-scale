FROM sha256:9649878d5264e487216fae34839cc91f20711506f186d6b6953405e45384f7e7
RUN /opt/miniconda3/bin/conda install -n testbed -y python=3.8 numpy pip
RUN cd /testbed && /opt/miniconda3/envs/testbed/bin/python -m pip install -e .
ENV LANG=C.UTF-8 LC_ALL=C.UTF-8
RUN /opt/miniconda3/envs/testbed/bin/python -m pip install --no-cache-dir pytest==7.4.4
