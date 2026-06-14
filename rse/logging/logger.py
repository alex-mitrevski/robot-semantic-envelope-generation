from termcolor import colored

class Logger(object):
    def __init__(self, component_name: str,
                 info_color: str='green',
                 warning_color: str='yellow',
                 error_color: str='red'):
        self.component_name = component_name
        self.info_color = info_color
        self.warning_color = warning_color
        self.error_color = error_color

    def info(self, msg: str) -> None:
        print(colored(f'[{self.component_name}] {msg}', self.info_color))

    def warn(self, msg: str) -> None:
        print(colored(f'[{self.component_name}] {msg}', self.warning_color))

    def error(self, msg: str) -> None:
        print(colored(f'[{self.component_name}] {msg}', self.error_color))