import argparse


def parse_args():
	parser = argparse.ArgumentParser(description='MixRec-PyTorch Params')
	parser.add_argument('--lr', default=1e-4, type=float)
	parser.add_argument('--batch', default=512, type=int)
	parser.add_argument('--reg', default=1e-4, type=float)
	parser.add_argument('--epoch', default=100, type=int)
	parser.add_argument('--decay', default=0.96, type=float)
	parser.add_argument('--save_path', default='tem', type=str)
	parser.add_argument('--latdim', default=16, type=int)
	parser.add_argument('--sampNum', default=40, type=int)
	parser.add_argument('--gnn_layer', default=2, type=int)
	parser.add_argument('--hyperNum', default=128, type=int)
	parser.add_argument('--trnNum', default=10000, type=int)
	parser.add_argument('--load_model', default=None, type=str)
	parser.add_argument('--shoot', default=10, type=int)
	parser.add_argument('--data', default='beibei', type=str)
	parser.add_argument('--deep_layer', default=2, type=int)
	parser.add_argument('--mult', default=1.0, type=float)
	parser.add_argument('--keepRate', default=0.5, type=float)
	parser.add_argument('--graphSampleN', default=20000, type=int)
	parser.add_argument('--testgraphSampleN', default=40000, type=int)
	parser.add_argument('--tstEpoch', default=3, type=int)
	parser.add_argument('--leaky', default=0.5, type=float)
	parser.add_argument('--temp', default=1.0, type=float)
	parser.add_argument('--tempGlobal', default=1.0, type=float)
	parser.add_argument('--ssl_reg', default=1e-5, type=float)
	parser.add_argument('--sslGlobal_reg', default=1e-5, type=float)
	parser.add_argument('--tstNum', default=-1, type=int)
	parser.add_argument('--device', default='cuda', type=str)
	parser.add_argument('--behNum', default=4, type=int, help='number of behaviors')
	parser.add_argument('--version', default='auto', type=str, help='model version: mixrec, mixrec_bei, or auto')
	args = parser.parse_args()
	args.decay_step = max(args.trnNum // args.batch, 1)
	return args


args = parse_args()


