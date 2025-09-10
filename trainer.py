import numpy as np
import torch
from params import args
from data_handler import DataHandler, transpose, transToLsts, negSamp
from model import MixRecTorch
from utils import log


class Trainer:
	def __init__(self, device='cuda'):
		self.handler = DataHandler()
		self.handler.LoadData()  # 这里会设置args.behNum
		self.device = torch.device(device if torch.cuda.is_available() and device == 'cuda' else 'cpu')
		# 在数据加载后初始化模型，确保args.behNum已经被正确设置
		# 根据参数选择版本
		if args.version == 'auto':
			version = 'mixrec_bei' if args.data == 'beibei' else 'mixrec'
		else:
			version = args.version
		self.model = MixRecTorch(args.user, args.item, args.latdim, args.behNum, args.hyperNum, 
								version=version, data_name=args.data).to(self.device)
		self.opt = torch.optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=args.reg)

	def _to_sparse_tensor(self, mat):
		idx, data, shape = transToLsts(mat)
		idx = torch.LongTensor(idx).t()
		data = torch.FloatTensor(data)
		sparse_tensor = torch.sparse_coo_tensor(idx, data, torch.Size(shape), dtype=torch.float32, device=self.device)
		# 确保稀疏张量是coalesced的
		return sparse_tensor.coalesce()

	def sampleTrainBatch(self, batchIds, itmnum, label):
		preSamp = list(np.random.permutation(itmnum))
		temLabel = label[batchIds].toarray()
		batch = len(batchIds)
		temlen = batch * 2 * args.sampNum
		uIntLoc = [None] * temlen
		iIntLoc = [None] * temlen
		cur = 0
		for i in range(batch):
			posset = np.reshape(np.argwhere(temLabel[i] != 0), [-1])
			negset = negSamp(temLabel[i], preSamp)
			poslocs = np.random.choice(posset, args.sampNum)
			neglocs = np.random.choice(negset, args.sampNum)
			for j in range(args.sampNum):
				uIntLoc[cur] = uIntLoc[cur + temlen // 2] = batchIds[i]
				iIntLoc[cur] = poslocs[j]
				iIntLoc[cur + temlen // 2] = neglocs[j]
				cur += 1
		return uIntLoc, iIntLoc

	def sampleTestBatch(self, batchIds, label, tstInt):
		batch = len(batchIds)
		temTst = tstInt[batchIds]
		temLabel = label[batchIds].toarray()
		temlen = batch * 100
		uIntLoc = [None] * temlen
		iIntLoc = [None] * temlen
		tstLocs = [None] * batch
		cur = 0
		for i in range(batch):
			posloc = temTst[i]
			negset = np.reshape(np.argwhere(temLabel[i] == 0), [-1])
			rdnNegSet = np.random.permutation(negset)[:99]
			locset = np.concatenate((rdnNegSet, np.array([posloc])))
			tstLocs[i] = locset
			for j in range(100):
				uIntLoc[cur] = batchIds[i]
				iIntLoc[cur] = locset[j]
				cur += 1
		return uIntLoc, iIntLoc, temTst, tstLocs

	def calcRes(self, preds, temTst, tstLocs):
		hit = 0
		ndcg = 0
		for j in range(preds.shape[0]):
			predvals = list(zip(preds[j], tstLocs[j]))
			predvals.sort(key=lambda x: x[0], reverse=True)
			shoot = list(map(lambda x: x[1], predvals[:args.shoot]))
			if temTst[j] in shoot:
				hit += 1
				ndcg += np.reciprocal(np.log2(shoot.index(temTst[j]) + 2))
		return hit, ndcg

	def test_one_epoch(self):
		epochHit, epochNdcg = [0] * 2
		ids = self.handler.tstUsrs
		num = len(ids)
		tstBat = args.batch
		steps = int(np.ceil(num / tstBat))
		posItms = self.handler.tstInt[ids]
		pckAdjs, pckTpAdjs, usrs, itms, pckRandAdj, pckRandTpAdj = self.handler.sampleLargeGraph(ids, list(set(posItms)), sampNum=args.testgraphSampleN)
		adjs = [self._to_sparse_tensor(m) for m in pckAdjs]
		tpAdjs = [self._to_sparse_tensor(m) for m in pckTpAdjs]
		pckLabel = transpose(transpose(self.handler.label[usrs])[itms])
		usrIdMap = dict(map(lambda x: (usrs[x], x), range(len(usrs))))
		itmIdMap = dict(map(lambda x: (itms[x], x), range(len(itms))))
		ids = list(map(lambda x: usrIdMap[x], ids))
		itmMapping = (lambda x: None if (x is None) else itmIdMap[x])
		pckTstInt = np.array(list(map(lambda x: itmMapping(self.handler.tstInt[usrs[x]]), range(len(usrs)))))
		for i in range(steps):
			st = i * tstBat
			ed = min((i + 1) * tstBat, num)
			batIds = ids[st: ed]
			uLocs, iLocs, temTst, tstLocs = self.sampleTestBatch(batIds, pckLabel, pckTstInt)
			uLocs = torch.LongTensor(uLocs).to(self.device)
			iLocs = torch.LongTensor(iLocs).to(self.device)
			self.model.eval()
			with torch.no_grad():
				preds, _, _ = self.model(adjs, tpAdjs, uLocs, iLocs, keep_rate=1.0)
			hit, ndcg = self.calcRes(preds.cpu().numpy().reshape(ed - st, 100), temTst, tstLocs)
			epochHit += hit
			epochNdcg += ndcg
			log('Steps %d/%d: hit = %d, ndcg = %d' % (i, steps, hit, ndcg), save=False, oneline=True)
		ret = dict()
		ret['HR'] = epochHit / num
		ret['NDCG'] = epochNdcg / num
		return ret

	def train_one_epoch(self):
		num = len(self.handler.trnUsrs)
		sfIds = np.random.permutation(self.handler.trnUsrs)[:args.trnNum]
		epochLoss = 0.0
		epochPreLoss = 0.0
		epochRegLoss = 0.0
		num = len(sfIds)
		steps = int(np.ceil(num / args.batch))
		pckAdjs, pckTpAdjs, usrs, itms, pckRandAdj, pckRandTpAdj = self.handler.sampleLargeGraph(sfIds)
		adjs = [self._to_sparse_tensor(m) for m in pckAdjs]
		tpAdjs = [self._to_sparse_tensor(m) for m in pckTpAdjs]
		dis_adjs = [self._to_sparse_tensor(m) for m in [pckRandAdj]]
		dis_tp_adjs = [self._to_sparse_tensor(m) for m in [pckRandTpAdj]]
		pckLabel = transpose(transpose(self.handler.label[usrs])[itms])
		usrIdMap = dict(map(lambda x: (usrs[x], x), range(len(usrs))))
		sfIds = list(map(lambda x: usrIdMap[x], sfIds))
		for i in range(steps):
			st = i * args.batch
			ed = min((i + 1) * args.batch, num)
			batIds = sfIds[st: ed]
			uLocs, iLocs = self.sampleTrainBatch(batIds, pckAdjs[0].shape[1], pckLabel)
			uLocs = torch.LongTensor(uLocs).to(self.device)
			iLocs = torch.LongTensor(iLocs).to(self.device)
			self.model.train()
			preds, ssl_loss, ssl_global_loss = self.model(adjs, tpAdjs, uLocs, iLocs, 
														  keep_rate=args.keepRate, 
														  dis_adjs=dis_adjs, 
														  dis_tp_adjs=dis_tp_adjs)
			sampNum = preds.shape[0] // 2
			posPred = preds[:sampNum]
			negPred = preds[sampNum:]
			preLoss = torch.clamp(1.0 - (posPred - negPred), min=0.0).mean()
			
			# 计算正则化损失
			reg_loss = 0.0
			for param in self.model.parameters():
				reg_loss += torch.norm(param, p=2)
			reg_loss = args.reg * reg_loss
			
			# 总损失
			loss = preLoss + reg_loss + args.ssl_reg * ssl_loss + args.sslGlobal_reg * ssl_global_loss
			
			self.opt.zero_grad()
			loss.backward()
			self.opt.step()
			
			epochLoss += loss.item()
			epochPreLoss += preLoss.item()
			epochRegLoss += reg_loss.item()
			log('Step %d/%d: loss=%.4f, preLoss=%.4f, regLoss=%.4f, ssl=%.4f, sslGlobal=%.4f' % 
				(i, steps, loss.item(), preLoss.item(), reg_loss.item(), ssl_loss.item(), ssl_global_loss.item()), 
				save=False, oneline=True)
		return {'Loss': epochLoss / steps, 'preLoss': epochPreLoss / steps, 'regLoss': epochRegLoss / steps}


