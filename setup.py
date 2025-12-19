from setuptools import setup
import os
from glob import glob

package_name = 'penet_ros2'

setup(
    name=package_name,
    version='0.2.0',
    packages=[package_name, 'penet_core'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='penet_ros2',
    maintainer_email='noreply@example.com',
    description='ROS2 wrapper for PENet depth completion with internal Mask R-CNN segmentation',
    license='MIT',
    # tests_require=['pytest'],
    entry_points={'console_scripts': ['penet_node = penet_ros2.penet_node:main']},
)