# Pluto swarm platform - image for the Airlink hardware rig and for local simulation.
# NOT BUILT OR TESTED (the authoring sandbox had no Docker daemon). Build once and run the smoke
# test below before sending it to Drona Aviation.
#
#   docker build -t pluto-swarm .
#   docker run --rm pluto-swarm                                   # simulation smoke test
#   docker run --rm --network host \
#       -v $PWD/configs:/app/configs -v $PWD/results:/app/results \
#       --device /dev/video0 \
#       pluto-swarm python3 scripts/run_hardware.py --config configs/hardware.yaml --dry-run
FROM ros:humble-ros-base

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONPATH=/app MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY swarm swarm
COPY scripts scripts
COPY configs configs
COPY tests tests
COPY ros2_ws ros2_ws

# Build the optional ROS 2 wrapper package (needs the ROS environment).
RUN . /opt/ros/humble/setup.sh && cd ros2_ws && colcon build --symlink-install

# Fast sanity check at build time (full suite: `pytest tests`).
RUN python3 -m pytest -q -x -p no:cacheprovider tests/test_core.py

# The ROS entrypoint sources /opt/ros/humble; also source our workspace when present.
RUN echo 'source /app/ros2_ws/install/setup.bash 2>/dev/null || true' >> /root/.bashrc
CMD ["python3", "scripts/run_sim.py", "--config", "configs/task2_circle.yaml", "--quiet", "--out", "/tmp/sim_smoke"]
