from setuptools import find_packages, setup
import os

package_name = 'human_smplx_estimator'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Enrico Martini',
    maintainer_email='enrico.martini@univr.it',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'human_smplx_estimator = human_smplx_estimator.human_smplx_estimator:main',
            'smplx_recorder = human_smplx_estimator.smplx_recorder:main',
            'smplx_realtime = human_smplx_estimator.smplx_realtime:main',
            'smplx_offline = human_smplx_estimator.smplx_offline:main'
        ],
    },
)
