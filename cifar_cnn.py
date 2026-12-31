import pickle

import math

import torch
import torch.nn as nn
import torch.nn.functional as fn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torch.accelerator import current_accelerator, is_available
from torchvision.transforms import v2

# The (w)orking (d)irectory, with a (s)lash
wds = "data/"

# From: https://cave.cs.toronto.edu/kriz/cifar.html 
def unpickle(file):
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding = "bytes")
    return dict

def test_model(model, testing_loader, device):
	correct_examples = 0
	total_examples   = testing_data.__len__()

	# For computational convenience, disable gradient calculations when not training
	with torch.no_grad():
		for i, data in enumerate(testing_loader, start = 0):
			# Grab the testing example and corresponding label
			xi, yi = data

			# Move the data to the GPU's VRAM
			xi = xi.to(device)
			yi = yi.to(device)

			# Get the model prediction for the current example
			oi    = model(xi)
			ypred = torch.argmax(oi, dim = 1)

			correct_examples += (ypred == yi).sum().item()

	print(f'Model testing accuracy: {100 * correct_examples / total_examples} %')

class CifarDataset(Dataset):
	def __init__(self, batches, augment = False):
		"""
		INPUT:
		 * batches (dictionary): a dictionary obtained by unpickling the CIFAR-10 dataset from https://cave.cs.toronto.edu/kriz/cifar.html
		
		OUTPUT:
		 * nothing
		"""

		self.Nbatches = len(batches)
		self.batches  = batches
		self.lengths  = []

		# Track the number of items in each batch
		for k in range(self.Nbatches):
			self.lengths.append(len(batches[k][b'labels']))

			# Convert input data and labels into PyTorch data types
			self.batches[k][b"data"]   = torch.from_numpy(self.batches[k][b"data"]).to(torch.float32)
			self.batches[k][b"labels"] = torch.tensor(self.batches[k][b"labels"], dtype = torch.long)

		# Augment only the training data!
		if augment: self._augment_data()

	def _augment_data(self):
		for k in range(self.Nbatches):
			data   = self.batches[k][b"data"]
			labels = self.batches[k][b"labels"]

			augmented_data = []
			augmented_labels = []
			for i in range(self.lengths[k]):
				# For roughly 50% of the examples, add an augmented example
				rand = torch.rand(())
				if rand < 0.5: continue

				# Clone a new example to augment
				new_example = data[i].detach().clone()
				new_label = labels[i].detach().clone()

				# Either scale the image brightness, or horizontally flip the data
				rand = torch.rand(())
				if rand < 0.5:
					# Randomly scale pixel brightness by some amount (make sure image stays 255 brightness at most)
					new_example *= 0.5 + torch.rand(())
					new_example  = new_example.clamp(0, 255)
				else:
					side_len    = int(math.sqrt(len(new_example) // 3))
					new_example = torch.flip(new_example.reshape(3, side_len, side_len), dims = (2,)).flatten()

				# Do a cheap appendage using Python
				augmented_data.append(new_example)
				augmented_labels.append(new_label)

				# Update the count of examples
				self.lengths[k] += 1

			# Update the data and labels
			self.batches[k][b"data"]   = torch.cat((data, torch.stack(augmented_data)))
			self.batches[k][b"labels"] = torch.cat((labels, torch.stack(augmented_labels)))

	def __len__(self):
		"""
		INPUT:
		 * nothing
	
		OUTPUT:
		 * (int): the number of training examples across all batches
		"""

		# Sum over every training batch
		return sum(self.lengths)

	def __getitem__(self, idx):
		"""
		INPUT:
		 * idx (int): the index of the training example considered. Batches are contiguously placed next to one another, with indices 
		  continuing between batches uninterrupted (ordering of batches is how you ordered them in __init__).
	
		OUTPUT:
		 * (Array[3, 1024], int): 3 RGB channels of a 32x32 image, with an integer label denoting its class 
		"""

		# Initial batch searching
		curr_batch = 0
		index_sum  = 0

		# Loop through batches until the index can be reached
		while (index_sum + self.lengths[curr_batch] <= idx):
			index_sum   += self.lengths[curr_batch]
			curr_batch  += 1

		# Grab the data (3 RGB channels of input image) and label
		imgs  = self.batches[curr_batch][b"data"][idx - index_sum]
		label = self.batches[curr_batch][b"labels"][idx - index_sum]

		# Reshape images to be unflattened to three color channels and a 2D image
		height = width = int(math.sqrt(len(imgs) // 3))
		imgs   = imgs.reshape((3, height, width))
		
		return imgs, label

class CNN(nn.Module):
	def __init__(self):
		"""
		INPUT:
		 * nothing
		
		OUTPUT:
		 * nothing
		"""

		super().__init__()

		# Define the (c)onvolutional (l)ayers
		self.cl1 = nn.Conv2d(in_channels = 3,  out_channels = 32, kernel_size = 3, padding = "same")
		self.cl2 = nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size = 3, padding = "same")
		self.cl3 = nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size = 3, padding = "same")
		self.cl4 = nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size = 3, padding = "same")

		# Define the (p)ooling (l)ayers
		self.pl1 = nn.MaxPool2d(kernel_size = 2, stride = 2)

		# Define the (f)ully-(c)onnected layers
		# - account for the 2 pooling layers that reduces image size by factor of 4
		self.fc1 = nn.Linear(in_features = 2048, out_features = 128)
		self.fc2 = nn.Linear(in_features = 128, out_features = 10)

	def forward(self, x):
		"""
		INPUT:
		 * x (Array[3, 1024]): an input image with three color channels for R, G, B
		
		OUTPUT:
		 * y (Array[10]): the strength of each of class label in the current training example
		"""

		# Apply the convolutional layers (and pooling layers)
		l1 = self.pl1(fn.relu(self.cl1(x)))
		l2 = self.pl1(fn.relu(self.cl2(l1)))
		l3 = fn.relu(self.cl3(l2))

		l4 = fn.relu(self.cl4(l3))
		l4 = l4.flatten(start_dim = 1, end_dim = 3)

		# Apply the fully-connected layers
		l5 = fn.relu(self.fc1(l4))
		y  = self.fc2(l5)

		return y

"""INITIALIZE MODEL & DATA"""

train_batches = []
for j in range(1, 5):
    train_batches.append(unpickle(wds + f"data_batch_{j}"))

# Save the last training set for validation: data should be shuffled already, but good to be careful!
valid_batches = [unpickle(wds + "data_batch_5")]
test_batches  = [unpickle(wds + "test_batch")]

training_data = CifarDataset(train_batches, augment = True)
valid_data    = CifarDataset(valid_batches) 
testing_data  = CifarDataset(test_batches)

metadata      = unpickle(wds + "batches.meta")
label_names   = metadata[b"label_names"]

batch_size    = 100
train_loader  = DataLoader(training_data, batch_size = batch_size, shuffle = True)
test_loader   = DataLoader(testing_data,  batch_size = batch_size, shuffle = True)
valid_loader  = DataLoader(valid_data,    batch_size = batch_size, shuffle = True)

# Find a hardware accelerator to use
device = current_accelerator().type if is_available() else "cpu"
print(f"Device {device} is being used")

# Create our CNN, and move its parameters to the CPU
model = CNN()
model.to(device)

# Use the multiclass logisitic regression loss
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr = 1e-2, weight_decay = 1e-2)

# Create an inverse sqrt learning rate
inverse_sqrt_lr = lambda x : 1 / math.sqrt(x + 1) 
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda = inverse_sqrt_lr)

"""TRAIN MODEL"""

Nepochs = 50
Ntrain  = training_data.__len__()
for epoch in range(Nepochs):
	loss_epoch = 0.0
	
	for i, data in enumerate(train_loader, start = 0):
		# Reset all the parameter partial derivatives to 0
		optimizer.zero_grad()

		# Grab the training example and corresponding label
		xi, yi = data

		# Move the data to the GPU's VRAM
		xi = xi.to(device)
		yi = yi.to(device)

		# Perform the forward pass
		#  - oi is a (10 x 1)-sized output for example i
		oi = model(xi)
		
		loss = loss_fn(oi, yi)
		loss_epoch += loss

		# Perform the backward pass
		loss.backward()
		optimizer.step()
		
	# Update the learning rate every epoch
	scheduler.step()

	print(f"Epoch: {epoch} \t epoch loss: {loss_epoch}")

print("Training complete")

"""TEST MODEL WITH VALIDATION DATA"""
test_model(model, valid_loader, device)

"""TEST MODEL WITH TESTING DATA"""
test_model(model, test_loader, device)
