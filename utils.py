import time


class TimeLogger:
	def __init__(self):
		self.saveDefault = True
		self.last = time.time()

	def log(self, s, save=True, oneline=False):
		if oneline:
			print(s, end='\r')
		else:
			print(s)
		self.last = time.time()


logger = TimeLogger()

def log(msg, save=True, oneline=False):
	logger.log(msg, save=save, oneline=oneline)


