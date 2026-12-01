import {createListener} from './listener.mjs';
import {studio} from './studio.mjs';

const listener = createListener();
await Promise.all([listener.start(), studio(listener).start()]);
