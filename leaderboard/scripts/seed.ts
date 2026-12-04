import { store } from '../lib/db.ts';
const s = store();
if (s.participants().length || s.challenges().length) {
    console.log('Seed skipped: database already contains records.');
    s.db.close();
    process.exit(0);
}
const people = ['NeuralFox', 'PixelMage', 'Ghost.exe', 'ByteKnight', 'NullPointer', 'SudoQueen', 'DeepBlue', 'ArcadeZero'];
const games = [['Prompt Arena', 'AI prompting challenge', 100, 250, 20], ['Vision Quest', 'Computer vision challenge', 80, 200, 10], ['Bot Battle', 'Competitive AI game', 120, 300, 0], ['Code Breaker', 'Programming puzzle', 150, 350, 10], ['AI Trivia', 'AI knowledge challenge', 50, 150, 0]] as const;
for (const nickname of people)
    s.mutate('participant.save', { name: nickname, nickname, active: true }, 'demo');
for (const [name, description, completed_points, won_points, lost_points] of games)
    s.mutate('challenge.save', { name, description, completed_points, won_points, lost_points, active: true }, 'demo');
for (let i = 0; i < people.length; i++)
    for (let j = 0; j < Math.max(2, 5 - Math.floor(i / 2)); j++)
        s.mutate('result.record', { participant_id: i + 1, challenge_id: j + 1, status: i === 0 || ((i + j) % 3 === 0) ? 'won' : (i + j) % 5 === 0 ? 'lost' : 'completed' }, 'demo');
console.log('Demo data created.');
s.db.close();
