from setuptools import setup, find_packages

setup(name='rse',
      version='1.0.0',
      description='A library for extracting semantic envelopes for robot execution',
      author='Alex Mitrevski',
      author_email='alemitr@chalmers.se',
      keywords='robotics, robot execution, execution monitoring, robot interpretability',
      packages=find_packages(exclude=['contrib', 'docs', 'tests'])
)
