import os
# 设置环境变量避免MKL问题
os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import torch
# 设置PyTorch使用CPU后端避免MKL问题
torch.backends.mkl.enabled = False
torch.backends.mkldnn.enabled = False

import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from params import args


def sparse_mm(sparse_mat, dense_mat):
	return torch.sparse.mm(sparse_mat, dense_mat)


class MixRecTorch(nn.Module):
	def __init__(self, num_users, num_items, emb_dim, beh_num, hyper_num, version='mixrec', data_name=None):
		super().__init__()
		self.num_users = num_users
		self.num_items = num_items
		self.emb_dim = emb_dim
		self.beh_num = beh_num
		self.hyper_num = hyper_num
		self.data_name = data_name
		
		# 处理auto模式
		if version == 'auto':
			if data_name == 'beibei':
				self.version = 'mixrec_bei'
			else:
				self.version = 'mixrec'
		else:
			self.version = version
		
		self.user_embed = nn.Embedding(num_users, emb_dim)
		self.item_embed = nn.Embedding(num_items, emb_dim)
		self.uhyper = nn.Parameter(torch.randn(emb_dim, hyper_num) * 0.01)
		self.ihyper = nn.Parameter(torch.randn(emb_dim, hyper_num) * 0.01)
		
		# 精确复现原始实现：mixrec_bei版本使用固定权重
		if self.version == 'mixrec_bei':
			# 严格按照原始实现：硬编码权重，不参与训练
			# 使用register_buffer确保权重与模型一起移动到正确的设备
			self.register_buffer('behavior_weights', torch.tensor([0.05, 0.8, 0.15], dtype=torch.float32))
		else:
			# mixrec版本不使用行为权重
			self.behavior_weights = None
		
		self.reset_parameters()

	def reset_parameters(self):
		nn.init.xavier_uniform_(self.user_embed.weight)
		nn.init.xavier_uniform_(self.item_embed.weight)
	
	def get_behavior_weights(self):
		"""获取当前行为权重（用于调试）"""
		if self.behavior_weights is not None:
			return self.behavior_weights.detach().cpu().numpy()
		return None

	def edge_dropout(self, adjs, keep_rate=1.0):
		"""对稀疏矩阵进行边dropout"""
		if keep_rate >= 1.0:
			return adjs
		dropped_adjs = []
		for adj in adjs:
			# 确保稀疏张量是coalesced的
			adj = adj.coalesce()
			# 获取稀疏矩阵的indices和values
			indices = adj.indices()
			values = adj.values()
			# 随机dropout
			dropout_mask = torch.rand(values.size(0), device=values.device) < keep_rate
			new_values = values * dropout_mask.float()
			# 重新构建稀疏矩阵
			dropped_adj = torch.sparse_coo_tensor(indices, new_values, adj.size(), dtype=adj.dtype, device=adj.device)
			dropped_adjs.append(dropped_adj)
		return dropped_adjs

	def message_propagate(self, lats, adjs, keep_rate=1.0):
		res = []
		# 应用边dropout
		dropped_adjs = self.edge_dropout(adjs, keep_rate)
		
		# 检查adjs长度是否与beh_num匹配
		if len(dropped_adjs) != self.beh_num:
			# 如果adjs只有一个元素（如dis_adjs），则复制到所有行为
			if len(dropped_adjs) == 1:
				dropped_adjs = dropped_adjs * self.beh_num
			else:
				raise ValueError(f"adjs长度({len(dropped_adjs)})与beh_num({self.beh_num})不匹配")
		
		for b in range(self.beh_num):
			lat = sparse_mm(dropped_adjs[b], lats)
			# 精确复现原始实现：mixrec_bei版本使用固定权重
			if self.version == 'mixrec_bei' and self.behavior_weights is not None:
				# 严格按照原始实现：直接使用硬编码权重
				lat = lat * self.behavior_weights[b]
			res.append(lat)
		return res

	def hyper_propagate(self, lats, hyper):
		edges = []
		nodes = []
		for b in range(self.beh_num):
			if self.version == 'mixrec':
				# MixRec版本：完整的超图传播
				# 步骤1：hyperEdge1 = Activate(tf.transpose(adj) @ lats[b], self.actFunc)
				edge1 = F.leaky_relu(hyper.t() @ lats[b], negative_slope=args.leaky)  # [hyper_num, emb_dim]
				
				# 步骤2：hyperEdge = tf.transpose(FC(tf.transpose(hyperEdge1), args.hyperNum, activation=self.actFunc))
				edge1_t = edge1.t()  # [emb_dim, hyper_num]
				fc_layer = nn.Linear(args.hyperNum, args.hyperNum, device=edge1_t.device)
				fc_output = fc_layer(edge1_t)  # [emb_dim, hyperNum]
				fc_output = F.leaky_relu(fc_output, negative_slope=args.leaky)  # 应用leakyRelu激活函数
				edge = fc_output.t()  # [hyperNum, emb_dim]
				
				# 步骤3：hyperNodes.append(adj @ hyperEdge)
				# 原始实现中hyperEdge应该是[hyper_num, hyper_num]形状
				edge_reshaped = edge[:self.hyper_num, :self.hyper_num]  # [hyper_num, hyper_num]
				node = hyper @ edge_reshaped  # [N, hyper_num] @ [hyper_num, hyper_num] = [N, hyper_num]
				# 将node从[hyper_num]维度映射回[emb_dim]维度
				output_layer = nn.Linear(self.hyper_num, self.emb_dim, device=node.device)
				node = output_layer(node)  # [N, hyper_num] -> [N, emb_dim]
			else:  # mixrec_bei版本
				# MixRec_bei版本：简化的超图传播，直接使用激活后的结果
				# 步骤1：hyperEdge = Activate(tf.transpose(adj) @ lats[b], self.actFunc)
				edge = F.leaky_relu(hyper.t() @ lats[b], negative_slope=args.leaky)  # [hyper_num, emb_dim]
				
				# 步骤2：hyperNodes.append(adj @ hyperEdge)
				# 直接使用矩阵乘法：[N, hyper_num] @ [hyper_num, emb_dim] = [N, emb_dim]
				node = hyper @ edge  # [N, hyper_num] @ [hyper_num, emb_dim] = [N, emb_dim]
			
			edges.append(edge)  # 存储超图边表示
			nodes.append(node)
		return edges, nodes

	def calc_node_ssl(self, nodelat, _nodelat, nodelat_):
		"""计算Node SSL损失"""
		# 添加数值稳定性检查
		if torch.isnan(nodelat).any() or torch.isnan(_nodelat).any() or torch.isnan(nodelat_).any():
			return torch.tensor(0.0, device=nodelat.device)
		
		pos_score = torch.exp(torch.sum(nodelat * _nodelat, dim=1) / args.temp)
		neg_score = torch.sum(torch.exp(nodelat @ nodelat_.t() / args.temp), dim=1)
		
		# 检查是否有inf或nan
		if torch.isnan(pos_score).any() or torch.isinf(pos_score).any():
			return torch.tensor(0.0, device=nodelat.device)
		if torch.isnan(neg_score).any() or torch.isinf(neg_score).any():
			return torch.tensor(0.0, device=nodelat.device)
		
		loss = torch.sum(-torch.log(pos_score / (neg_score + 1e-8) + 1e-8))
		return loss

	def calc_global_ssl(self, target_hyper, pos_hyper, neg_hyper):
		"""计算Global SSL损失"""
		# 添加数值稳定性检查
		if torch.isnan(target_hyper).any() or torch.isnan(pos_hyper).any() or torch.isnan(neg_hyper).any():
			return torch.tensor(0.0, device=target_hyper.device)
		
		pos_score = torch.exp(torch.sum(target_hyper * pos_hyper) / args.tempGlobal)
		neg_score = torch.exp(torch.sum(target_hyper * neg_hyper) / args.tempGlobal)
		
		# 检查是否有inf或nan
		if torch.isnan(pos_score).any() or torch.isinf(pos_score).any():
			return torch.tensor(0.0, device=target_hyper.device)
		if torch.isnan(neg_score).any() or torch.isinf(neg_score).any():
			return torch.tensor(0.0, device=target_hyper.device)
		
		loss = torch.sum(-torch.log(pos_score / (pos_score + neg_score + 1e-8) + 1e-8))
		return loss

	def forward(self, adjs, tp_adjs, uids, iids, keep_rate=1.0, dis_adjs=None, dis_tp_adjs=None):
		device = self.user_embed.weight.device
		u0 = self.user_embed(torch.arange(self.num_users, device=device))
		i0 = self.item_embed(torch.arange(self.num_items, device=device))
		
		# 检查初始嵌入是否有nan
		if torch.isnan(u0).any() or torch.isnan(i0).any():
			print("Warning: Initial embeddings contain NaN values")
			u0 = torch.nan_to_num(u0, nan=0.0)
			i0 = torch.nan_to_num(i0, nan=0.0)
		
		uuHyper = u0 @ self.uhyper
		iiHyper = i0 @ self.ihyper
		
		# 检查超图嵌入是否有nan
		if torch.isnan(uuHyper).any() or torch.isnan(iiHyper).any():
			print("Warning: Hyper embeddings contain NaN values")
			uuHyper = torch.nan_to_num(uuHyper, nan=0.0)
			iiHyper = torch.nan_to_num(iiHyper, nan=0.0)
		ulats = [u0]
		ilats = [i0]
		dis_ulats = [u0]
		dis_ilats = [i0]
		
		# 获取唯一用户和物品ID用于SSL（纯PyTorch实现，避免MKL）
		def unique_torch(x):
			# 使用torch操作实现去重，避免MKL
			sorted_x, _ = torch.sort(x)
			diff = torch.cat([torch.tensor([True], device=x.device), sorted_x[1:] != sorted_x[:-1]])
			return sorted_x[diff]
		
		uniq_uids = unique_torch(uids)
		uniq_iids = unique_torch(iids) 
		
		# 创建扰动版本用于SSL
		dis_uhyper = self.uhyper[torch.randperm(self.uhyper.size(0), device=device)]
		dis_ihyper = self.ihyper[torch.randperm(self.ihyper.size(0), device=device)]
		dis_uEmbed = u0[torch.randperm(u0.size(0), device=device)]
		dis_iEmbed = i0[torch.randperm(i0.size(0), device=device)]
		dis_uuHyper = dis_uEmbed @ dis_uhyper
		dis_iiHyper = dis_iEmbed @ dis_ihyper
		
		ssl_loss = 0.0
		ssl_global_loss = 0.0
		
		for layer in range(args.gnn_layer):
			# 正常消息传播
			ulat_behs = self.message_propagate(ilats[-1], adjs, keep_rate)
			ilat_behs = self.message_propagate(ulats[-1], tp_adjs, keep_rate)
			ulat = torch.stack(ulat_behs).sum(0)
			ilat = torch.stack(ilat_behs).sum(0)
			
			# 超图传播
			huE_behs, huN_behs = self.hyper_propagate(ulat_behs, uuHyper)
			hiE_behs, hiN_behs = self.hyper_propagate(ilat_behs, iiHyper)
			huN = torch.stack(huN_behs).sum(0)
			hiN = torch.stack(hiN_behs).sum(0)
			
			# 更新表示
			ulats.append(ulat + huN + ulats[-1])
			ilats.append(ilat + hiN + ilats[-1])
			
			# SSL计算
			if dis_adjs is not None and dis_tp_adjs is not None:
				# 扰动消息传播
				dis_ulat_behs = self.message_propagate(dis_ilats[-1], dis_adjs, keep_rate)
				dis_ilat_behs = self.message_propagate(dis_ulats[-1], dis_tp_adjs, keep_rate)
				dis_ulat = torch.stack(dis_ulat_behs).sum(0)
				dis_ilat = torch.stack(dis_ilat_behs).sum(0)
				
				# 扰动超图传播
				dis_huE_behs, dis_huN_behs = self.hyper_propagate(dis_ulat_behs, dis_uuHyper)
				dis_hiE_behs, dis_hiN_behs = self.hyper_propagate(dis_ilat_behs, dis_iiHyper)
				dis_huN = torch.stack(dis_huN_behs).sum(0)
				dis_hiN = torch.stack(dis_hiN_behs).sum(0)
				
				# 更新扰动表示
				dis_ulats.append(dis_ulat + dis_huN + dis_ulats[-1])
				dis_ilats.append(dis_ilat + dis_hiN + dis_ilats[-1])
				
				# 计算SSL损失
				target_huE = F.normalize(huE_behs[-1], dim=1)
				target_hiE = F.normalize(hiE_behs[-1], dim=1)
				target_huE = torch.sum(target_huE, dim=0)
				target_hiE = torch.sum(target_hiE, dim=0)
				
				dis_huE = F.normalize(dis_huE_behs[-1], dim=1)
				dis_hiE = F.normalize(dis_hiE_behs[-1], dim=1)
				dis_huE = torch.sum(dis_huE, dim=0)
				dis_hiE = torch.sum(dis_hiE, dim=0)
				
				# Global SSL
				for b in range(self.beh_num - 1):
					pos_huE = F.normalize(huE_behs[b], dim=1)
					pos_hiE = F.normalize(hiE_behs[b], dim=1)
					pos_huE = torch.sum(pos_huE, dim=0)
					pos_hiE = torch.sum(pos_hiE, dim=0)
					
					ssl_global_loss += self.calc_global_ssl(target_huE, pos_huE, dis_huE)
					ssl_global_loss += self.calc_global_ssl(target_hiE, pos_hiE, dis_hiE)
				
				# Node SSL
				target_huN = huN_behs[-1]
				target_hiN = hiN_behs[-1]
				node_u_lat = F.normalize(target_huN[uniq_uids], dim=1)
				node_i_lat = F.normalize(target_hiN[uniq_iids], dim=1)
				
				for b in range(self.beh_num - 1):
					_node_u_lat = F.normalize(huN_behs[b][uniq_uids], dim=1)
					_node_i_lat = F.normalize(hiN_behs[b][uniq_iids], dim=1)
					
					ssl_loss += self.calc_node_ssl(node_u_lat, _node_u_lat, node_u_lat)
					ssl_loss += self.calc_node_ssl(node_i_lat, _node_i_lat, node_i_lat)
		
		# 最终表示
		u_all = torch.stack(ulats).sum(0)
		i_all = torch.stack(ilats).sum(0)
		pckU = u_all[uids]
		pckI = i_all[iids]
		preds = (pckU * pckI).sum(-1)
		
		# 归一化SSL损失
		if self.beh_num > 1:
			ssl_loss = ssl_loss / (self.beh_num - 1)
			ssl_global_loss = ssl_global_loss / (self.beh_num - 1)
		
		return preds, ssl_loss, ssl_global_loss


