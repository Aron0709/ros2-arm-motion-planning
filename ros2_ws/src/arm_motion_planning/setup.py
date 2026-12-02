from glob import glob

from setuptools import find_packages, setup

package_name = "arm_motion_planning"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
        ("share/" + package_name + "/urdf", glob("urdf/*.urdf")),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="Aron0709",
    maintainer_email="Aron0709@users.noreply.github.com",
    description="ROS 2 planning service wrapping the arm_planner core library",
    license="MIT",
    entry_points={
        "console_scripts": [
            "planner_node = arm_motion_planning.planner_node:main",
        ],
    },
)
