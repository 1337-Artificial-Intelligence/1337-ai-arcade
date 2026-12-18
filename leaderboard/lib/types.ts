export type Status = 'completed' | 'won' | 'lost';
export type Participant = {
    id: number;
    name: string;
    nickname: string;
    active: number;
    created_at: string;
};
export type Challenge = {
    id: number;
    name: string;
    description: string;
    completed_points: number;
    won_points: number;
    lost_points: number;
    active: number;
};
export type Result = {
    id: number;
    participant_id: number;
    challenge_id: number;
    status: Status;
    points: number;
    admin: string;
    reason: string;
    updated_at: string;
    revision: number;
    participant_name: string;
    challenge_name: string;
};
export type Player = {
    id: number;
    name: string;
    nickname: string;
    total: number;
    completed: number;
    won: number;
    played: number;
    rank: number;
};
export type PublicData = {
    players: Player[];
    challenges: Challenge[];
    updatedAt: string;
};
export type AdminData = {
    participants: Participant[];
    challenges: Challenge[];
    results: Result[];
    history: History[];
    admin: string;
};
export type History = {
    id: number;
    result_id: number;
    participant_id: number;
    challenge_id: number;
    old_points: number | null;
    new_points: number;
    old_status: Status | null;
    new_status: Status;
    admin: string;
    reason: string;
    created_at: string;
};
export interface PlayerProfile {
    player: Player;
    results: {
        id: number;
        challenge_name: string;
        status: Status;
        points: number;
        updated_at: string;
    }[];
}
