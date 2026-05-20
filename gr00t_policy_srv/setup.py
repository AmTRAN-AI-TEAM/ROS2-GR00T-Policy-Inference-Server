from setuptools import find_packages, setup


package_name = "gr00t_policy_srv"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="robertlo",
    maintainer_email="longann890621@gmail.com",
    description="GR00T policy ROS2 service",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "groot_service_node = gr00t_policy_srv.groot_service_node:main",
            "test_groot_client = gr00t_policy_srv.test_groot_client:main",
            "groot_dataset_eval_client = gr00t_policy_srv.groot_dataset_eval_client:main",
        ],
    },
)
