import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'warehouse_controller'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Sashwat',                       # keep your own maintainer / email / license lines
    maintainer_email='todo@todo.todo',
    description='Warehouse multi-robot controller and coordination-level pallet transport',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'controller_node = warehouse_controller.controller_node:main',
            'pallet_transport_node = warehouse_controller.pallet_transport_node:main',
        ],
    },
)
