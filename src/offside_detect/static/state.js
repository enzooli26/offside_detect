// One analysis session per page. Drafts are indexed by source frame.
export const session = { job: null, result: null, file: null, busy: false };
export const view = {
  frame: 0,
  active: 0,
  dots: [],
  estimate: null,
  editing: false,
  visible: true,
  loaded: false,
  saving: false,
  image: null,
  requestId: 0,
};
export const drafts = new Map();
export const broadcast = () => session.result?.mode === "broadcast_review";
export const files = () => "/files/" + session.job + "/";
export const at = () => session.result?.events.find((e) => e.frame === view.frame);
export const reviewed = () => session.result?.reviews?.find((e) => e.frame === view.frame);
