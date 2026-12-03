from setuptools import find_packages, setup

package_name = 'smplx_viewer'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    # GLSL shaders are loaded next to dynamic_viewer/Viewer.py, so they must be installed with the module.
    package_data={'smplx_viewer.dynamic_viewer': ['resources/*.vs', 'resources/*.fs', 'LICENSE']},
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=False,
    maintainer='Enrico Martini',
    maintainer_email='enrico.martini@univr.it',
    description='Live SMPL-X viewer for /human_smplx based on COMETH-viewer (raylib)',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'smplx_viewer = smplx_viewer.smplx_viewer_node:main',
        ],
    },
)
