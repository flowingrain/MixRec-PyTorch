import os
# 设置环境变量避免MKL问题
os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import torch
# 设置PyTorch使用CPU后端避免MKL问题
torch.backends.mkl.enabled = False
torch.backends.mkldnn.enabled = False

from params import args
from trainer import Trainer
from utils import log


def main():
	log('Start')
	trainer = Trainer(device=args.device)
	for ep in range(args.epoch):
		test = (ep % args.tstEpoch == 0)
		res = trainer.train_one_epoch()
		log('Epoch %d/%d Train: Loss=%.4f, preLoss=%.4f, regLoss=%.4f' % 
			(ep, args.epoch, res['Loss'], res['preLoss'], res['regLoss']))
		if test:
			res = trainer.test_one_epoch()
			log('Epoch %d/%d Test: HR=%.4f, NDCG=%.4f' % (ep, args.epoch, res['HR'], res['NDCG']))
		print()
	# 最终测试
	res = trainer.test_one_epoch()
	log('Final Test: HR=%.4f, NDCG=%.4f' % (res['HR'], res['NDCG']))


if __name__ == '__main__':
	main()
