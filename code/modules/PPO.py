import torch
import torch.nn as nn
from torch.distributions import Normal

print("============================================================================================")
device = torch.device('cpu')
if (torch.cuda.is_available()):
    device = torch.device('cuda:0')
    torch.cuda.empty_cache()
    print("Device set to : " + str(torch.cuda.get_device_name(device)))
else:
    print("Device set to : cpu")
print("============================================================================================")


class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []

    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size):
        super(ActorCritic, self).__init__()

        self.action_dim = action_dim
        # actor

        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh()
        )

        # critic
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

        # mean head
        self.mean_head = nn.Linear(hidden_size, action_dim)

        # log std head
        self.std_head = nn.Linear(hidden_size, action_dim)

    def forward(self):
        raise NotImplementedError

    def act(self, state):

        mean = self.mean_head(self.actor(state))
        log_std = self.std_head(self.actor(state))
        std = torch.exp(log_std)

        dist = Normal(mean, std)

        action = dist.sample()
        action_logprob = dist.log_prob(action).sum(dim=-1)
        state_val = self.critic(state)

        return action, action_logprob, state_val

    def evaluate(self, state, action):
        mean = self.mean_head(self.actor(state))
        log_std = self.std_head(self.actor(state))
        std = torch.exp(log_std)

        dist = Normal(mean, std)

        action_logprobs = dist.log_prob(action).sum(dim=-1)
        state_values = self.critic(state)

        return action_logprobs, state_values


class PPO(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip):
        super(PPO, self).__init__()
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs

        self.buffer = RolloutBuffer()

        self.policy = ActorCritic(state_dim, action_dim, hidden_dim).to(device)

        self.policy_old = ActorCritic(state_dim, action_dim, hidden_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.policy.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = torch.optim.Adam(self.policy.critic.parameters(), lr=lr_critic)
        self.MseLoss = nn.MSELoss()


    def select_action(self, state):

        with torch.no_grad():
            state = torch.FloatTensor(state).to(device)
            action, action_logprob, state_val = self.policy_old.act(state)

        self.buffer.states.append(state)
        self.buffer.actions.append(action)
        self.buffer.logprobs.append(action_logprob)
        self.buffer.state_values.append(state_val)

        return action.unsqueeze(1)


    def update(self):
        # Monte Carlo estimate of returns
        rewards = []
        discounted_reward = 0
        for reward in reversed(self.buffer.rewards):
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward.tolist())
        # Normalizing the rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        # critic_rewards = rewards
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        # convert list to tensor
        old_states = torch.squeeze(torch.stack([self.buffer.states[0]], dim=0)).detach().to(device)
        old_actions = torch.squeeze(torch.stack([self.buffer.actions[0]], dim=0)).detach().to(device)
        old_logprobs = torch.squeeze(torch.stack([self.buffer.logprobs[0]], dim=0)).detach().to(device)
        old_state_values = torch.squeeze(torch.stack([self.buffer.state_values[0]], dim=0)).detach().to(device)

        # calculate advantages
        advantages = rewards.detach() - old_state_values.detach()

        # Optimize policy for K epochs
        for search_step in range(self.K_epochs):
            # Evaluating old actions and values
            logprobs, state_values = self.policy.evaluate(old_states, old_actions)

            # match state_values tensor dimensions with rewards tensor
            state_values = torch.squeeze(state_values)

            # Finding the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Finding Surrogate Loss
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            # final loss of clipped objective PPO
            policy_loss = -torch.min(surr1, surr2)
            value_loss = self.MseLoss(state_values, rewards)

            # actor gradient step
            self.actor_optimizer.zero_grad()
            policy_loss.mean().backward()
            self.actor_optimizer.step()

            # critic gradient step
            self.critic_optimizer.zero_grad()
            value_loss.backward()
            self.critic_optimizer.step()

            print('Search Step: {}/{} Policy loss: {} Value loss: {}'.format(search_step,self.K_epochs,policy_loss.mean().item(), value_loss.item()))
        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # clear buffer
        self.buffer.clear()

    def save(self, checkpoint_path):
        torch.save(self.policy_old.state_dict(), checkpoint_path)

    def load(self, checkpoint_path):
        self.policy_old.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))
        self.policy.load_state_dict(torch.load(checkpoint_path, map_location=lambda storage, loc: storage))