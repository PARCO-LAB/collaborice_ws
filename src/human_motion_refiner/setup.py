from setuptools import find_packages, setup

package_name = 'human_motion_refiner'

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
    maintainer='parco',
    maintainer_email='enrico.martini@univr.it',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [ 
            'human_motion_refiner = human_motion_refiner.human_motion_refiner:main'
        ],
    },
)
