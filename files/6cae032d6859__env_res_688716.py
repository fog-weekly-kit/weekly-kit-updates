# SPDX-License-Identifier: GPL-3.0-only
# RuBP17/AlphaDou, 13e740c08c3b653c2bef6ca345fc8fa6adc7d362, douzero/env/env_res.py
# Modified 2027-01-02: retain ResNet observation encoding and its dependencies only. See NOTICE.md.
from collections import Counter
import numpy as np

Card2Column = {3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7,
               11: 8, 12: 9, 13: 10, 14: 11, 17: 12}

NumOnes2Array = {0: np.array([0, 0, 0, 0]),
                 1: np.array([1, 0, 0, 0]),
                 2: np.array([1, 1, 0, 0]),
                 3: np.array([1, 1, 1, 0]),
                 4: np.array([1, 1, 1, 1])}

def _get_one_hot_array(num_left_cards, max_num_cards):
    """
    A utility function to obtain one-hot endoding
    """
    one_hot = np.zeros(max_num_cards)
    one_hot[num_left_cards - 1] = 1

    return one_hot

def _cards2array(list_cards):
    """
    A utility function that transforms the actions, i.e.,
    A list of integers into card matrix. Here we remove
    the six entries that are always zero and flatten the
    the representations.
    """
    if len(list_cards) == 0:
        return np.zeros(54, dtype=np.int8)

    matrix = np.zeros([4, 13], dtype=np.int8)
    jokers = np.zeros(2, dtype=np.int8)
    counter = Counter(list_cards)
    for card, num_times in counter.items():
        if card < 20:
            matrix[:, Card2Column[card]] = NumOnes2Array[num_times]
        elif card == 20:
            jokers[0] = 1
        elif card == 30:
            jokers[1] = 1
    return np.concatenate((matrix.flatten('F'), jokers))

def _action_seq_list2array(action_seq_list, model_type="old"):
    if model_type == "general":
        position_map = {"landlord": 0, "landlord_up": 1, "landlord_down": 2}
        action_seq_array = np.ones((len(action_seq_list), 57)) * -1  # Default Value -1 for not using area
        for row, list_cards in enumerate(action_seq_list):
            if list_cards:
                action_seq_array[row, :54] = _cards2array(list_cards[1])
                for pos in position_map:
                    if list_cards[0] == pos:
                        action_seq_array[row, 54 + position_map[pos]] = 1
                    else:
                        action_seq_array[row, 54 + position_map[pos]] = 0
    elif model_type == "resnet":
        action_seq_array = np.ones((len(action_seq_list), 54)) * -1  # Default Value -1 for not using area
        for row, list_cards in enumerate(action_seq_list):
            if list_cards:
                action_seq_array[row, :] = _cards2array(list_cards[1])
    else:
        action_seq_array = np.zeros((len(action_seq_list), 54))
        for row, list_cards in enumerate(action_seq_list):
            if list_cards:
                action_seq_array[row, :] = _cards2array(list_cards[1])
        action_seq_array = action_seq_array.reshape(5, 162)
    return action_seq_array

def _process_action_seq(sequence, length=15, new_model=True):
    """
    A utility function encoding historical moves. We
    encode 15 moves. If there is no 15 moves, we pad
    with zeros.
    """
    sequence = sequence[-length:].copy()
    if new_model:
        sequence = sequence[::-1]
    if len(sequence) < length:
        empty_sequence = [[] for _ in range(length - len(sequence))]
        empty_sequence.extend(sequence)
        sequence = empty_sequence
    return sequence

def _get_obs_resnet(infoset, position):
    num_legal_actions = len(infoset.legal_actions)
    my_handcards = _cards2array(infoset.player_hand_cards)
    my_handcards_batch = np.repeat(my_handcards[np.newaxis, :],
                                   num_legal_actions, axis=0)

    other_handcards = _cards2array(infoset.other_hand_cards)
    if infoset.player_position == "landlord":
        bid_info = np.array([[1, 0.5, 1],
                             [1, 1, 1],
                             [1, 5, -4],
                             [1, 1, 1]]).flatten()
        # bid_info = np.array([[1, 1, 1],
        #                      [1, 1, 1],
        #                      [1, 1, 1],
        #                      [1, 1, 1]]).flatten()
    else:
        bid_info = np.array([[1, 0.2, 1],
                             [1, 3.5, 1],
                             [1, 5, 4],
                             [1.035, 1, 0.15]]).flatten()
        # bid_info = np.array([[1, 1, 1],
        #                      [1, 1, 1],
        #                      [1, 1, 1],
        #                      [1, 1, 1]]).flatten()

    bid_info_batch = np.repeat(bid_info[np.newaxis, :],
                               num_legal_actions, axis=0)
    if infoset.player_position == "landlord":
        # multiply_info = np.array([1, 0.8, 1.3])
        multiply_info = np.array([1, 1, 1])
    else:
        multiply_info = np.array([1, 2.5, 1.2])
        # multiply_info = np.array([1, 1, 1])
    multiply_info_batch = np.repeat(multiply_info[np.newaxis, :],
                                    num_legal_actions, axis=0)

    three_landlord_cards = _cards2array(infoset.three_landlord_cards)

    my_action_batch = np.zeros(my_handcards_batch.shape)
    for j, action in enumerate(infoset.legal_actions):
        my_action_batch[j, :] = _cards2array(action)

    landlord_num_cards_left = _get_one_hot_array(
        infoset.num_cards_left_dict['landlord'], 20)

    landlord_up_num_cards_left = _get_one_hot_array(
        infoset.num_cards_left_dict['landlord_up'], 17)

    landlord_down_num_cards_left = _get_one_hot_array(
        infoset.num_cards_left_dict['landlord_down'], 17)

    other_handcards_left_list = []
    for pos in ["landlord", "landlord_up", "landlord_up"]:
        if pos != position:
            other_handcards_left_list.extend(infoset.all_handcards[pos])

    landlord_played_cards = _cards2array(
        infoset.played_cards['landlord'])

    landlord_up_played_cards = _cards2array(
        infoset.played_cards['landlord_up'])

    landlord_down_played_cards = _cards2array(
        infoset.played_cards['landlord_down'])

    num_cards_left = np.hstack((
        landlord_num_cards_left,  # 20
        landlord_up_num_cards_left,  # 17
        landlord_down_num_cards_left))

    x_batch = np.hstack((
        bid_info_batch,  # 12
        multiply_info_batch))  # 3
    x_no_action = np.hstack((
        bid_info,
        multiply_info))
    z = np.vstack((
        num_cards_left,
        my_handcards,  # 54
        other_handcards,  # 54
        three_landlord_cards,  # 54
        landlord_played_cards,  # 54
        landlord_up_played_cards,  # 54
        landlord_down_played_cards,  # 54
        _action_seq_list2array(_process_action_seq(infoset.card_play_action_seq, 32), model_type="resnet")
    ))
    # if position == 'landlord':
    #     m = -np.ones((32, 54))
    #     z = np.vstack((
    #         num_cards_left,
    #         my_handcards,  # 54
    #         other_handcards,  # 54
    #         three_landlord_cards,  # 54
    #         landlord_played_cards,  # 54
    #         landlord_up_played_cards,  # 54
    #         landlord_down_played_cards,  # 54
    #         m
    #     ))
    _z_batch = np.repeat(
        z[np.newaxis, :, :],
        num_legal_actions, axis=0)
    my_action_batch = my_action_batch[:,np.newaxis,:]
    z_batch = np.zeros([len(_z_batch),40,54],int)
    for i in range(0,len(_z_batch)):
        z_batch[i] = np.vstack((my_action_batch[i],_z_batch[i]))
    obs = {
        'position': position,
        'x_batch': x_batch.astype(np.float32),
        'z_batch': z_batch.astype(np.float32),
        'legal_actions': infoset.legal_actions,
        'x_no_action': x_no_action.astype(np.int8),
        'z': z.astype(np.int8),
    }
    return obs
